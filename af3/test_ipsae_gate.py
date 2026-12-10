"""Test directional ipSAE with synthetic matrices and confidence files."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from ipsae_gate import main, protein_ipsae


class IpSAETests(unittest.TestCase):
    def test_asymmetric_scores_with_interleaved_chains(self):
        pae = [[0, 8, 0, 10, 0], [1, 0, 3, 0, 0], [0, 4, 0, 20, 0],
               [2, 0, 10, 0, 0], [0, 0, 0, 0, 0]]
        chain_ids = ['T', 'B', 'T', 'B', 'other']
        self.assertEqual(protein_ipsae(pae, chain_ids, ('B', 'T')), (0.3, 1 / 17))
        self.assertEqual(protein_ipsae(pae, chain_ids, ('T', 'B')), (1 / 17, 0.3))

    def test_cutoff_is_strict(self):
        pae = [[0, 9.99, 10, 10.01], [10, 0, 0, 0], [10, 0, 0, 0], [10, 0, 0, 0]]
        forward, reverse = protein_ipsae(pae, ['A', 'B', 'B', 'B'], ('A', 'B'))
        self.assertAlmostEqual(forward, 1 / (1 + 9.99 ** 2), places=14)
        self.assertEqual(reverse, 0.0)

    def test_no_contacts_scores_zero(self):
        self.assertEqual(protein_ipsae([[0, 10], [12, 0]], ['A', 'B'], ('A', 'B')), (0, 0))

    def test_short_interface_has_one_angstrom_floor(self):
        self.assertEqual(protein_ipsae([[0, 1], [1, 0]], ['A', 'B'], ('A', 'B')), (0.5, 0.5))

    def test_distance_scale_uses_each_anchors_partner_count(self):
        token_chains = ['A', 'A'] + ['B'] * 43
        n = len(token_chains)
        pae = [[30 for _ in range(n)] for _ in range(n)]
        pae[0][2:44] = [3] * 42
        d0 = 1.24 * 3 - 1.8
        self.assertAlmostEqual(protein_ipsae(pae, token_chains, ('A', 'B'))[0], 1 / (1 + (3 / d0) ** 2))
        pae[1][2] = 1.5
        self.assertAlmostEqual(protein_ipsae(pae, token_chains, ('A', 'B'))[0], 1 / (1 + 1.5 ** 2))

    def test_invalid_input_fails(self):
        with self.assertRaisesRegex(ValueError, 'square PAE'):
            protein_ipsae([[0, 1]], ['A', 'B'], ('A', 'B'))
        with self.assertRaisesRegex(ValueError, 'must occur'):
            protein_ipsae([[0, 1], [1, 0]], ['A', 'C'], ('A', 'B'))
        with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
            protein_ipsae([[0, float('nan')], [1, 0]], ['A', 'B'], ('A', 'B'))


class IpSAEGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.reference = root / 'reference'
        self.candidate = root / 'candidate'
        self.reference.mkdir()
        self.candidate.mkdir()

    def write_pose(self, directory, sample, value):
        path = directory / f'fold_sample{sample}_confidences.json'
        path.write_text(json.dumps({'token_chain_ids': ['A', 'B'], 'pae': [[0, 1], [value, 0]]}))
        return path

    def run_gate(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([str(arg) for arg in args])
        return status, output.getvalue()

    def test_single_file_tolerance_is_directional(self):
        reference = self.write_pose(self.reference, 0, 1)
        candidate = self.write_pose(self.candidate, 0, 1.0001)
        status, _ = self.run_gate(reference, candidate)
        self.assertEqual(status, 0)
        self.write_pose(self.candidate, 0, 1.001)
        status, output = self.run_gate(reference, candidate)
        self.assertEqual(status, 1)
        self.assertIn('A->B 0.50000000 -> 0.50000000', output)
        self.assertIn('0/1 passed', output)

    def test_directory_checks_every_pose_and_skips_summaries(self):
        for sample in range(6):
            self.write_pose(self.reference, sample, 1)
            self.write_pose(self.candidate, sample, 1)
        (self.candidate / 'fold_sample0_summary_confidences.json').write_text('{}')
        status, output = self.run_gate(self.reference, self.candidate)
        self.assertEqual(status, 0)
        self.assertIn('6/6 references had nonzero', output)
        self.write_pose(self.candidate, 5, 2)
        status, output = self.run_gate(self.reference, self.candidate)
        self.assertEqual(status, 1)
        self.assertIn('5/6 passed', output)

    def test_missing_pose_fails(self):
        self.write_pose(self.reference, 0, 1)
        self.write_pose(self.reference, 1, 1)
        self.write_pose(self.candidate, 0, 1)
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main([str(self.reference), str(self.candidate)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('Missing in candidate: fold_sample1_confidences.json', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
