"""Generator client logic with a fake Space (no network): padding, our mask is sent, caps, quota, retries."""

import dataclasses

import gradio_client
import numpy as np
import pytest
from PIL import Image

from config_schema import load_config
from pipeline import generate as G


class FakeJob:
    def __init__(self, result=None, exc=None):
        self._result, self._exc = result, exc

    def result(self, timeout=None):
        if self._exc:
            raise self._exc
        return self._result


class FakeClient:
    """Records the submitted inputs and returns a solid-colour 768x1024 'try-on' image."""
    instances = []

    def __init__(self, space, token=None, verbose=False):
        self.space, self.token, self.calls, self.fail_with = space, token, [], []
        FakeClient.instances.append(self)

    def submit(self, editor, garment, desc, is_checked, is_checked_crop, steps, seed, api_name):
        self.calls.append(dict(mask=np.array(Image.open(editor["layers"][0]["path"])), person=np.array(
            Image.open(editor["background"]["path"])), is_checked=is_checked, crop=is_checked_crop,
            steps=steps, seed=seed, desc=desc, api_name=api_name))
        if self.fail_with:
            return FakeJob(exc=self.fail_with.pop(0))
        out = self._tmp / f"out{len(self.calls)}.png"
        Image.fromarray(np.full((1024, 768, 3), 200, np.uint8)).save(out)
        return FakeJob(result=(str(out), str(out)))


@pytest.fixture
def fake_space(monkeypatch, tmp_path):
    FakeClient.instances = []
    FakeClient._tmp = tmp_path
    monkeypatch.setattr(gradio_client, "Client", FakeClient)
    monkeypatch.setattr(gradio_client, "handle_file", lambda p: {"path": p})
    monkeypatch.setattr(G, "_space_sha", lambda space, token: "abc123")
    return FakeClient


@pytest.fixture
def gen_cfg():
    return dataclasses.replace(load_config().models.generator, provider="hf_space", max_api_calls=3, retries=1)


def test_pad_unpad_round_trip_never_stretches():
    img = np.random.default_rng(0).integers(0, 256, (500, 900, 3), dtype=np.uint8)  # too wide for 3:4
    padded, pads = G.pad_to_aspect(img, 768, 1024, 1)
    assert abs(padded.shape[1] / padded.shape[0] - 0.75) < 0.01
    assert np.array_equal(G.unpad(padded, pads), img)
    same, none = G.pad_to_aspect(np.zeros((1024, 768, 3), np.uint8), 768, 1024, 1)
    assert none == (0, 0, 0, 0) and same.shape == (1024, 768, 3)


def test_our_mask_is_sent_and_auto_mask_is_off(fake_space, gen_cfg):
    person = np.zeros((1024, 768, 3), np.uint8)
    m_edit = np.zeros((1024, 768), bool)
    m_edit[300:600, 250:500] = True
    out, info = G.generate(gen_cfg, person, person, m_edit, G.new_state(), token="t")
    call = fake_space.instances[0].calls[0]
    assert call["is_checked"] is False and call["crop"] is False and call["api_name"] == "/tryon"
    assert np.array_equal(call["mask"][..., 0] > 0, m_edit)  # exactly our M_edit, white on black
    assert call["steps"] == gen_cfg.steps and call["seed"] == gen_cfg.seed
    assert out.shape == person.shape and info["space_sha"] == "abc123"


def test_non_3x4_input_comes_back_same_shape(fake_space, gen_cfg):
    person = np.zeros((800, 800, 3), np.uint8)
    out, info = G.generate(gen_cfg, person, person, np.ones((800, 800), bool), G.new_state())
    assert out.shape == person.shape
    assert sum(info["pads_tblr"]) > 0


def test_max_api_calls_cap(fake_space, gen_cfg):
    state = G.new_state()
    person, m = np.zeros((1024, 768, 3), np.uint8), np.ones((1024, 768), bool)
    for _ in range(gen_cfg.max_api_calls):
        G.generate(gen_cfg, person, person, m, state)
    with pytest.raises(G.GeneratorQuotaExhausted, match="max_api_calls"):
        G.generate(gen_cfg, person, person, m, state)
    assert state["calls"] == gen_cfg.max_api_calls


def test_quota_error_stops_further_calls_without_retry(fake_space, gen_cfg):
    state = G.new_state()
    person, m = np.zeros((1024, 768, 3), np.uint8), np.ones((1024, 768), bool)
    G.generate(gen_cfg, person, person, m, state)  # creates the client
    fake_space.instances[0].fail_with = [RuntimeError("You have exceeded your GPU quota (60s left)")]
    with pytest.raises(G.GeneratorQuotaExhausted, match="quota"):
        G.generate(gen_cfg, person, person, m, state)
    assert state["calls"] == 2  # no retry on quota
    with pytest.raises(G.GeneratorQuotaExhausted, match="skipped"):
        G.generate(gen_cfg, person, person, m, state)
    assert state["calls"] == 2  # fails fast, no new call


def test_transient_error_is_retried_once(fake_space, gen_cfg):
    state = G.new_state()
    person, m = np.zeros((1024, 768, 3), np.uint8), np.ones((1024, 768), bool)
    G.generate(gen_cfg, person, person, m, state)
    fake_space.instances[0].fail_with = [RuntimeError("connection reset")]
    out, info = G.generate(gen_cfg, person, person, m, state)
    assert info["attempts"] == 2 and state["calls"] == 3
