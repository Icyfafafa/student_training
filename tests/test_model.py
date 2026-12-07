import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from student.model import (
    BaseModelConfig, LoRAConfig, attach_lora, create_student, diagnostics,
    load_adapter, load_base_model, save_adapter, set_mode,
)


def adapter_weights(student):
    return {name: p.detach().cpu().clone() for name, p in student.model.named_parameters()
            if ".lora_A." in name or ".lora_B." in name}


def update_once(student, tokens):
    import torch

    params = [p for p in student.model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.05)
    loss = student.model(input_ids=tokens, labels=tokens).loss
    loss.backward()
    optimizer.step()
    return loss.detach()


class ConfigurationTests(unittest.TestCase):
    def test_invalid_configs(self):
        for kwargs in (
            {"rank": 0}, {"alpha": True}, {"dropout": 1}, {"dropout": float("nan")},
            {"target_modules": []}, {"target_modules": ("q_proj", "q_proj")},
            {"target_layers": (0, 0)}, {"target_layers": (-1,)}, {"target_layers": ()},
            {"bias": "lora_only"}, {"initialization": "pissa"}, {"adapter_dtype": "int8"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LoRAConfig(**kwargs)
        for kwargs in ({"revision": "main"}, {"dtype": "int8"}, {"device": "auto"}, {"model_id": "/local/base"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BaseModelConfig(**kwargs)


class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        cls.torch = torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        directory = cls.root / "base"
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=64, attention_bias=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            Qwen3ForCausalLM(config).save_pretrained(directory)
        cls.base = BaseModelConfig(model_id="fixture/qwen3", revision="a" * 40, local_dir=directory)
        cls.tokens = torch.tensor([[1, 7, 5, 8, 6, 4, 2, 1]])

    def logits(self, student):
        with self.torch.no_grad():
            return student.model(input_ids=self.tokens).logits.detach().clone()

    def assert_weights_equal(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def test_incomplete_base_is_rejected(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            directory = shutil.copytree(self.base.local_dir, Path(tmp) / "incomplete")
            weights = directory / "model.safetensors"
            state = {name: tensor.clone() for name, tensor in load_file(weights).items()}
            del state["model.layers.0.self_attn.q_proj.weight"]
            save_file(state, weights, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "Incomplete base weights.*q_proj.weight"):
                load_base_model(replace(self.base, local_dir=directory))

    def test_trainable_counts_and_selected_layers(self):
        attention = ("q_proj", "k_proj", "v_proj", "o_proj")
        mlp = ("gate_proj", "up_proj", "down_proj")
        for config, count in (
            (LoRAConfig(rank=2), 448), (LoRAConfig(rank=4), 896), (LoRAConfig(rank=8), 1792),
            (LoRAConfig(rank=2, target_modules=attention, target_layers=(1,)), 448),
            (LoRAConfig(rank=2, target_modules=attention + mlp), 2048),
        ):
            with self.subTest(config=config):
                student = create_student(self.base, config)
                info = diagnostics(student)
                self.assertEqual(info["trainable_parameters"], count)
                self.assertEqual(info["total_parameters"], info["base_parameters"] + count)
                self.assertTrue(info["frozen_parameters_valid"])
                self.assertTrue(all(".lora_" in name for name in info["trainable_names"]))
                if config.target_layers:
                    self.assertTrue(all(".layers.1." in name for name in info["trainable_names"]))
        with self.assertRaisesRegex(ValueError, "layer indices"):
            create_student(self.base, LoRAConfig(target_layers=(2,)))
        with self.assertRaisesRegex(ValueError, "Missing target projections"):
            create_student(self.base, LoRAConfig(target_modules=("absent",)))

    def test_initial_identity_gradients_and_update(self):
        student = load_base_model(self.base)
        self.assertEqual(diagnostics(student)["trainable_parameters"], 0)
        initial = self.logits(student)
        attach_lora(student, seed=17, training=False)
        self.torch.testing.assert_close(self.logits(student), initial, rtol=0, atol=0)
        set_mode(student, training=True)
        self.assertFalse(student.model.config.use_cache)
        before = adapter_weights(student)
        loss = update_once(student, self.tokens)
        self.assertTrue(self.torch.isfinite(loss).item())
        b_norm = 0.0
        for name, p in student.model.named_parameters():
            if ".lora_" not in name:
                self.assertFalse(p.requires_grad, name)
                self.assertIsNone(p.grad, name)
            else:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(self.torch.isfinite(p.grad).all().item(), name)
                if ".lora_A." in name:
                    self.assertEqual(p.grad.norm().item(), 0, name)
                else:
                    b_norm += p.grad.norm().item()
        self.assertGreater(b_norm, 0)
        self.assertTrue(any(not self.torch.equal(before[k], v) for k, v in adapter_weights(student).items()))
        with self.assertRaisesRegex(ValueError, "already has an adapter"):
            attach_lora(student)

    def test_portable_restore_evaluation_and_continue_without_fp32_rounding(self):
        base = replace(self.base, dtype="bfloat16")
        student = create_student(base, seed=27)
        update_once(student, self.tokens)
        set_mode(student, training=False)
        expected = self.logits(student)
        expected_weights = adapter_weights(student)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            checkpoint = save_adapter(student, root / "adapter")
            self.assertTrue((checkpoint / "adapter_model.safetensors").is_file())
            self.assertFalse((checkpoint / "model.safetensors").exists())
            metadata = json.loads((checkpoint / "student_adapter.json").read_text())
            self.assertEqual(metadata["base_model_id"], base.model_id)
            self.assertEqual(metadata["revision"], base.revision)
            self.assertEqual(metadata["adapter_dtypes"], ["torch.float32"])
            self.assertEqual(metadata["model_dtypes"], ["torch.bfloat16"])
            self.assertEqual(metadata["initialization_seed"], 27)
            self.assertEqual(metadata["trainable_parameters"], 0)
            self.assertEqual(metadata["trainable_when_training"], 896)
            peft = json.loads((checkpoint / "adapter_config.json").read_text())
            self.assertEqual(peft["base_model_name_or_path"], base.model_id)
            self.assertNotIn(str(base.local_dir), (checkpoint / "student_adapter.json").read_text())
            with self.assertRaises(FileExistsError):
                save_adapter(student, checkpoint)
            moved_base = replace(base, local_dir=shutil.copytree(base.local_dir, root / "different-base"))
            with self.assertRaisesRegex(ValueError, "Adapter requires"):
                load_adapter(checkpoint, base=replace(moved_base, revision="b" * 40))
            evaluation = load_adapter(checkpoint, base=moved_base)
            self.assertFalse(evaluation.model.training)
            self.assertEqual(diagnostics(evaluation)["trainable_parameters"], 0)
            self.assert_weights_equal(expected_weights, adapter_weights(evaluation))
            self.torch.testing.assert_close(self.logits(evaluation), expected, rtol=0, atol=0)
            continued = load_adapter(checkpoint, base=moved_base, training=True)
            self.assertEqual(diagnostics(continued)["trainable_parameters"], 896)
            self.assert_weights_equal(expected_weights, adapter_weights(continued))
            identity = id(continued.model)
            params = [id(p) for p in continued.model.parameters()]
            set_mode(continued, training=False)
            set_mode(continued, training=True)
            self.assertEqual(id(continued.model), identity)
            self.assertEqual([id(p) for p in continued.model.parameters()], params)
            update_once(continued, self.tokens)
            self.assertTrue(any(not self.torch.equal(expected_weights[k], v)
                                for k, v in adapter_weights(continued).items()))

    def test_seed_isolation_and_independent_initialization(self):
        base = load_base_model(self.base)
        state = self.torch.get_rng_state().clone()
        attach_lora(base, seed=12)
        self.assertTrue(self.torch.equal(state, self.torch.get_rng_state()))
        initial = adapter_weights(base)
        update_once(base, self.tokens)
        other = create_student(self.base, seed=12)
        self.assert_weights_equal(initial, adapter_weights(other))
        other_seed = create_student(self.base, seed=13)
        self.assertTrue(any(not self.torch.equal(initial[k], v) for k, v in adapter_weights(other_seed).items()))

    def test_checkpointing_modes_and_custom_adapter_dtype(self):
        base = replace(self.base, gradient_checkpointing=True)
        student = create_student(base, LoRAConfig(adapter_dtype="bfloat16", initialization="gaussian"))
        self.assertTrue(student.model.get_base_model().is_gradient_checkpointing)
        self.assertEqual(diagnostics(student)["adapter_dtypes"], ["torch.bfloat16"])
        self.assertEqual(diagnostics(student)["max_position_embeddings"], 64)
        self.assertFalse(student.model.config.use_cache)
        loss = update_once(student, self.tokens)
        self.assertTrue(self.torch.isfinite(loss).item())
        set_mode(student, training=False)
        self.assertFalse(student.model.get_base_model().is_gradient_checkpointing)
        self.assertTrue(student.model.config.use_cache)
        self.assertEqual(diagnostics(student)["trainable_parameters"], 0)

    def test_bias_all_restores_bias_updates(self):
        student = create_student(self.base, LoRAConfig(bias="all"))
        info = diagnostics(student)
        self.assertTrue(info["frozen_parameters_valid"])
        self.assertTrue(any(name.endswith(".bias") for name in info["trainable_names"]))
        update_once(student, self.tokens)
        set_mode(student, training=False)
        expected = self.logits(student)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            checkpoint = save_adapter(student, Path(tmp) / "bias")
            restored = load_adapter(checkpoint, base=self.base)
            self.torch.testing.assert_close(self.logits(restored), expected, rtol=0, atol=0)


@unittest.skipUnless(os.environ.get("STUDENT_GPU_TEST") == "1", "opt-in local-weight GPU integration")
class RealGPUIntegrationTests(unittest.TestCase):
    def test_real_qwen_default_adapter(self):
        import torch

        base = BaseModelConfig(local_dir=os.environ["STUDENT_MODEL_DIR"],
                               device=os.environ.get("STUDENT_GPU_DEVICE", "cuda:0"),
                               dtype=os.environ.get("STUDENT_MODEL_DTYPE", "bfloat16"))
        self.assertTrue(base.device.startswith("cuda"))
        student = load_base_model(base)
        tokens = torch.arange(1, 13, device=base.device).unsqueeze(0)
        with torch.no_grad():
            initial = student.model(input_ids=tokens).logits.cpu()
        attach_lora(student, seed=42, training=False)
        with torch.no_grad():
            torch.testing.assert_close(student.model(input_ids=tokens).logits.cpu(), initial, rtol=0, atol=0)
        set_mode(student, training=True)
        info = diagnostics(student)
        self.assertEqual(info["base_parameters"], 596_049_920)
        self.assertEqual(info["trainable_parameters"], 573_440)
        self.assertEqual(info["adapter_dtypes"], ["torch.float32"])
        self.assertTrue(info["frozen_parameters_valid"])
        update_once(student, tokens)
        grads = {name: p.grad for name, p in student.model.named_parameters() if p.requires_grad}
        self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads.values()))
        self.assertTrue(all(g.norm().item() == 0 for n, g in grads.items() if ".lora_A." in n))
        self.assertGreater(sum(g.norm().item() for n, g in grads.items() if ".lora_B." in n), 0)
        self.assertTrue(all(p.grad is None for p in student.model.parameters() if not p.requires_grad))
        set_mode(student, training=False)
        with torch.no_grad():
            saved_logits = student.model(input_ids=tokens).logits.cpu()
        weights = adapter_weights(student)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = save_adapter(student, Path(tmp) / "adapter")
            del student, grads
            restored = load_adapter(checkpoint, base=base)
            with torch.no_grad():
                torch.testing.assert_close(restored.model(input_ids=tokens).logits.cpu(), saved_logits, rtol=0, atol=0)
            restored_weights = adapter_weights(restored)
            for name in weights:
                torch.testing.assert_close(restored_weights[name], weights[name], rtol=0, atol=0)
            set_mode(restored, training=True)
            update_once(restored, tokens)
            self.assertTrue(any(not torch.equal(weights[n], p) for n, p in adapter_weights(restored).items()))
