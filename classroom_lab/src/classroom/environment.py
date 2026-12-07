import json
import math
import os
import signal
import shutil
import time
from pathlib import Path

import numpy as np
import requests
import hok.hok1v1.lib.interface as interface
from hok.common.gamecore_client import GamecoreClient
from hok.hok1v1 import HoK1v1
from . import paths

# Gamecore / SDK 地址：默认值即可（本机 WSL 直连 Windows gamecore）
GAMECORE_SERVER_ADDR = os.environ.get("GAMECORE_SERVER_ADDR", "127.0.0.1:23432")
AI_SERVER_ADDR = os.environ.get("AI_SERVER_ADDR", "127.0.0.1")
from hok.hok1v1.env1v1 import interface_default_config
from hok.hok1v1.hero_config import get_default_hero_config


class GameSession:
    def __init__(self, run_id, hero_id, output_dir, skill_id=None, opponent_hero_id=None):
        self.runtime = 'classroom-ppo-' + run_id
        self.output_dir = Path(output_dir)
        self.hero_id = int(hero_id)
        self.opponent_hero_id = int(opponent_hero_id) if opponent_hero_id is not None else int(hero_id)
        self.skill_id = skill_id
        self.processor = interface.Interface()
        if not self.processor.Init(interface_default_config):
            raise RuntimeError('SDK interface initialization failed')
        self.launcher = GamecoreClient(server_addr=GAMECORE_SERVER_ADDR, gamecore_req_timeout=10000,
                                      default_hero_config=get_default_hero_config())
        self.env = HoK1v1(self.runtime, self.launcher, self.processor,
                         ['tcp://0.0.0.0:35150', 'tcp://0.0.0.0:35151'],
                         aiserver_ip=AI_SERVER_ADDR)
        self.camp = None
        self._build_camp(self.hero_id, self.opponent_hero_id, skill_id)
        self.open = False
        self.episodes = []
        self.simulator_output = paths.GAMECORE / 'gamecore' / 'simulator_output'
        self._tower_penalty_steps = 0
        signal.signal(signal.SIGALRM, self._timeout)

    def _build_camp(self, hero_id, opponent_hero_id, skill_id=None):
        self.camp = {'mode': '1v1',
                     'heroes': [[{'hero_id': int(hero_id)}], [{'hero_id': int(opponent_hero_id)}]]}
        if skill_id is not None:
            for heroes in self.camp['heroes']:
                heroes[0]['skill_id'] = int(skill_id)

    def set_heroes(self, hero_id, opponent_hero_id=None, skill_id=None):
        """每局开局前换英雄/对手英雄（1v1）。"""
        self.hero_id = int(hero_id)
        self.opponent_hero_id = int(opponent_hero_id) if opponent_hero_id is not None else int(hero_id)
        if skill_id is not None:
            self.skill_id = skill_id
        self._build_camp(self.hero_id, self.opponent_hero_id, self.skill_id)

    def _timeout(self, signum, frame):
        raise TimeoutError('A game exceeded the 180-second wall-clock limit.')

    def reset(self, phase):
        signal.alarm(180)
        self.phase = phase
        self.episode_return = 0.0
        self.episode_steps = 0
        self.episode_started = time.monotonic()
        self.files_before = set(self.simulator_output.glob('*.json'))
        self._tower_penalty_steps = 0
        self.open = True
        obs, reward, done, states = self.env.reset(self.camp, use_common_ai=[False, True], eval=True)
        self.state = states[0]
        self.game_id = self.state.get('game_id')
        if isinstance(self.game_id, bytes):
            self.game_id = self.game_id.decode()
        # The SDK sgame_id and launcher game_id may differ; archive by actual match id when available.
        return self.state

    def step(self, action):
        obs, rewards, done, states = self.env.step([tuple(map(int, action)), (0,) * 6])
        reward = float(rewards[0][-1])
        if not np.isfinite(reward):
            raise FloatingPointError('Non-finite environment reward')
        self.state = states[0]
        # 无掩护进敌方塔：每步 -0.02，单局最多 60 步（仅此一条塔相关规则）。
        if self._under_uncovered_tower():
            if self._tower_penalty_steps < 60:
                self._tower_penalty_steps += 1
                reward -= 0.02
        self.episode_return += reward
        self.episode_steps += 1
        ended = bool(done[0] or done[1])
        if ended:
            row = {'phase': self.phase, 'game_id': self.game_id, 'return': self.episode_return,
                   'steps': self.episode_steps, 'sdk_frames': int(self.env.cur_frame_no),
                   'elapsed_seconds': round(time.monotonic() - self.episode_started, 3), 'completed': True}
            self.close()
            for attempt in range(20):
                new_results = set(self.simulator_output.glob('*.json')) - self.files_before
                if new_results:
                    break
                time.sleep(0.1)
            if len(new_results) != 1:
                raise RuntimeError('Expected one completed match JSON; found {}'.format(len(new_results)))
            result_file = new_results.pop()
            match = json.loads(result_file.read_text())
            row['match_id'] = result_file.stem
            row['win'] = bool(next(camp for camp in match['Camp'] if camp['Camp'] == 1)['Win'])
            row['gamecore_frames'] = match['FrameNum']
            row['own_money'] = match['Camp'][0]['MoneyCnt']
            row['opponent_money'] = match['Camp'][1]['MoneyCnt']
            replay_dir = self.output_dir / 'replays'
            replay_dir.mkdir(exist_ok=True)
            # The result JSON and ABS can become visible at different times on
            # the Windows/WSL mount. Never certify a replay-less game as success.
            for attempt in range(30):
                matches = list(self.simulator_output.glob('*' + result_file.stem + '*'))
                if any(path.suffix == '.abs' and path.stat().st_size>0 for path in matches):break
                time.sleep(0.1)
            if not any(path.suffix == '.abs' and path.stat().st_size>0 for path in matches):
                raise RuntimeError('Completed game is missing its ABS replay: '+result_file.stem)
            for artifact in matches:
                if artifact.suffix in ('.abs', '.json', '.stat'):
                    shutil.copy2(str(artifact), str(replay_dir / artifact.name))
            self.episodes.append(row)
            with (self.output_dir / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print('EPISODE ' + json.dumps(row), flush=True)
        return self.state, reward, ended

    def _under_uncovered_tower(self):
        """己方英雄是否在敌方建筑攻击范围内且没有己方小兵掩护。"""
        try:
            ego = next(v for v in self.state['req_pb'].hero_list
                       if v.runtime_id == self.state['player_id'])
            soldiers = [s for s in self.state['req_pb'].soldier_list
                        if s.camp == ego.camp and s.hp > 0]
            for organ in self.state['req_pb'].organ_list:
                if organ.camp == ego.camp or organ.hp <= 0:
                    continue
                if math.hypot(organ.location.x - ego.location.x,
                              organ.location.z - ego.location.z) < 8200:
                    covered = any(
                        math.hypot(organ.location.x - s.location.x,
                                   organ.location.z - s.location.z) < 8500
                        for s in soldiers
                    )
                    if not covered:
                        return True
        except Exception:
            return False
        return False

    def close(self):
        if self.open:
            try:
                self.env.close_game()
            finally:
                self.open = False
                signal.alarm(0)

    def stop_after_error(self):
        # An exception may leave the native SDK waiting for a response. Stop the
        # named simulator through HTTP instead of waiting on the normal handshake.
        signal.alarm(0)
        if self.open:
            try:
                requests.post('http://{}/v2/stopGame'.format(GAMECORE_SERVER_ADDR),
                              json={'runtime_id': self.runtime}, timeout=5).raise_for_status()
            finally:
                self.open = False
