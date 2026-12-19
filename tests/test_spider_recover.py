import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_slm.spider_recover import RecoveryCallback, _metrics_prefix


class RecoveryTests(unittest.TestCase):
    def test_metrics_prefix_requires_contiguous_finite_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            rows = [{"iteration": 4, "train_loss": 1.0}, {"iteration": 8, "train_loss": 0.5}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            payload, selected = _metrics_prefix(path, 4)
            self.assertEqual(selected, rows[:1])
            self.assertEqual(len(payload.splitlines()), 1)
            path.write_text(json.dumps({"iteration": 8, "train_loss": 1.0}) + "\n")
            with self.assertRaisesRegex(ValueError, "contiguous"):
                _metrics_prefix(path, 4)
            path.write_text(json.dumps({"iteration": 4, "train_loss": float("nan")}) + "\n")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                _metrics_prefix(path, 4)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the local MLX environment")
    def test_checkpoint_restores_adam_next_update(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_unflatten

        mx.random.seed(42)
        model = nn.Linear(3, 2)
        optimizer = optim.Adam(learning_rate=1e-5)

        def update(current, opt):
            loss_and_grad = nn.value_and_grad(current, lambda m: mx.sum(m(mx.ones((1, 3))) ** 2))
            _, gradients = loss_and_grad(current)
            opt.update(current, gradients)
            mx.eval(current.parameters(), opt.state)

        for _ in range(50):
            update(model, optimizer)
        rng = mx.array(mx.random.state[0])
        mx.eval(rng)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "training_metrics.jsonl").write_text("fixture\n")
            callback = RecoveryCallback(mx=mx, model=model, optimizer=optimizer, run_dir=root,
                                        source=root, source_identity={"checkpoints": {}}, original_rows=[],
                                        offset=0, rng_initial=rng, bindings={"fixture": True})
            with contextlib.redirect_stdout(io.StringIO()):
                callback._save_checkpoint(200, dict(tree_flatten(model.trainable_parameters())))
            checkpoint = root / "checkpoint-0000200"
            state = json.loads((checkpoint / "state.json").read_text())
            self.assertEqual(state["optimizer_updates"], 50)
            for name, expected in state["files_sha256"].items():
                self.assertEqual(hashlib.sha256((checkpoint / name).read_bytes()).hexdigest(), expected)
            restored_model = nn.Linear(3, 2)
            restored_model.load_weights(list(mx.load(str(checkpoint / "adapters.safetensors")).items()))
            restored_opt = optim.Adam(learning_rate=1e-5)
            restored_opt.state = tree_unflatten(list(mx.load(str(checkpoint / "optimizer.safetensors")).items()))
            update(model, optimizer)
            update(restored_model, restored_opt)
            restored = dict(tree_flatten(restored_model.parameters()))
            self.assertTrue(all(mx.array_equal(value, restored[key]).item()
                                for key, value in tree_flatten(model.parameters())))


if __name__ == "__main__":
    unittest.main()
