import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from depthModelMax.v4.common import write_json
from depthModelMax.v5.followup_window import next_window
from depthModelMax.v5.recovery_inputs import read


class WindowAllocationTests(unittest.TestCase):
    def test_use_guarded_continuations_and_seek_new_recipes(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            plan = {'window': {'calibration': {'id': 'scale'}}}
            deadline = time.time() + 2000
            decoder = next_window(out, plan, deadline)
            lora = next_window(out, plan, deadline)
            self.assertEqual((decoder, lora), ('vitl.decoder.w0000', 'vitl.lora.w0001'))
            prior = read(out / 'window_jobs' / (decoder + '.json'))
            write_json(out / 'sustained' / decoder / 'result.json', {
                'checkpoint': '/tmp/validated.pt', 'name': decoder, 'seed': 0, 'method': 'decoder',
                'window': prior, 'termination': 'pilot exposure',
                'development': {'passed': True, 'point': -.05},
                'confirmation': {'passed': True, 'point': -.025},
            })
            continued = next_window(out, plan, deadline)
            task = read(out / 'window_jobs' / (continued + '.json'))
            self.assertEqual(task['parent_name'], decoder)
            self.assertEqual(task['parent'], '/tmp/validated.pt')
            self.assertGreater(task['steps'], prior['steps'])
            self.assertEqual(next_window(out, plan, deadline), 'vitl.joint.w0003')
            self.assertIsNone(next_window(out, plan, time.time() + 60))


if __name__ == '__main__':
    unittest.main()
