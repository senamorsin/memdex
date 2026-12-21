"""Transfer tests use only synthetic personal ratings and catalogue vectors."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import humor_transfer as transfer


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorTransfer(unittest.TestCase):
    def test_predictions_do_not_depend_on_other_target_rows(self):
        y = np.array([0, 1] * 4)
        names = [transfer.M, transfer.R, *transfer.EXTRA]
        train = {name: np.eye(2)[y] for name in names}
        query = {name: np.eye(2) for name in names}
        batch = {name: x[[1, 0, 1, 1]] for name, x in query.items()}
        alone = transfer._scores(train, y, 4, query)
        together = transfer._scores(train, y, 4, batch)
        for name, values in alone.items():
            self.assertGreater(values[1], values[0], name)
            np.testing.assert_allclose(together[name], values[[1, 0, 1, 1]])

    def test_extended_locked_inputs_and_reject_training_overlap(self):
        pilot = [{"id": "p"}]
        controls = [{"id": "a"}, {"id": "b"}]
        catalogue = {k: {"sha256": sha} for k, sha in enumerate("abx")}
        files = {
            transfer.TRAIN: pilot,
            transfer.TEST: [],
            transfer.CONTROL: {"items": controls},
        }
        source = np.eye(3)[[2, 1, 0]]
        state = (
            {transfer.M: source, transfer.R: source},
            np.array([[0], [1], [0]]),
            None,
            None,
            None,
            catalogue,
        )
        with (
            patch.object(transfer, "inputs", return_value=state) as inputs,
            patch.object(transfer, "read", side_effect=files.get),
        ):
            for sha in ("p", "a", "b"):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    transfer._training([{"id": 2, "sha256": sha}])
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                transfer._training([{"id": 1, "sha256": "x"}])
            train, y, split = transfer._training([{"id": 2, "sha256": "x"}])
            inputs.assert_called_with(extra_fields=transfer.EXTRA)
        np.testing.assert_array_equal(train[transfer.M], source)
        self.assertEqual(y.tolist(), [0, 1, 0])
        self.assertEqual(split, 1)
