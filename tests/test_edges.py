"""
Edges drawn again at the frame's own size (adjust.edges).

The matting models are not needed for most of this: each is replaced by a
stand-in that answers as a model might, so what is tested is the three-way
split, where the models are asked, how their answers are put together, and each
edge pixel's share of light. A real photograph is used when the models are here.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from adjust import edges, segment  # noqa: E402
from adjust.render import LinearFrame  # noqa: E402
from faces.models import ModelsUnavailable  # noqa: E402


def _half(h=120, w=160, edge=60):
    """Chosen above row ``edge``, not below."""
    m = np.zeros((h, w), np.float32)
    m[:edge] = 1.0
    return m


class TestSplit:
    def test_the_unsure_band_reaches_its_width_each_side_of_the_edge(self):
        t = edges.trimap(_half(), 10)
        assert t[:49].min() == 1.0 and t[71:].max() == 0.0
        assert (t[51:69] == 0.5).all()

    def test_a_selection_with_no_edge_is_all_sure(self):
        assert (edges.trimap(np.ones((40, 40), np.float32), 5) == 1.0).all()

    def test_two_splits_are_sure_only_where_they_agree(self):
        a = edges.trimap(_half(edge=60), 5)
        b = edges.trimap(_half(edge=80), 5)
        both = edges.agreed(a, b)
        assert both[10, 0] == 1.0 and both[110, 0] == 0.0
        assert (both[60:80, 0] == 0.5).all()      # one says chosen, the other not

    def test_hair_widens_the_band_round_itself_only(self):
        t = edges.trimap(_half(), 4)
        hair = np.zeros_like(t)
        hair[40:60, 100:140] = 1.0
        wide = edges.widened(t, hair, 12)
        assert (wide[54:72, 120] == 0.5).all()          # well past the thin band, by the hair
        assert wide[48, 120] == 1.0                      # the middle of the hair stays sure
        assert wide[70, 20] == 0.0                       # the thin band elsewhere
        assert wide[10, 20] == 1.0


class TestDeciding:
    def test_vitmatte_is_asked_only_where_the_band_is_and_keeps_the_sure_parts(self, monkeypatch):
        monkeypatch.setattr(edges, "TILE", 64)
        monkeypatch.setattr(edges, "OVERLAP", 16)
        h, w = 300, 200
        t = np.zeros((h, w), np.float32)
        t[:100] = 1.0
        t[95:105] = 0.5
        asked = []

        def run(x):
            asked.append(x.shape)
            assert x.shape[1] == 4 and x.shape[2] % 32 == 0 and x.shape[3] % 32 == 0
            # The model is given the other side as what is chosen: answer 0.25 of
            # it, so the selection's own share is 0.75.
            return np.full((1, 1, x.shape[2], x.shape[3]), 0.25, np.float32)

        rgb = np.full((h, w, 3), 0.5, np.float32)
        out = edges.vitmatte(rgb, t, run=run)
        assert 0 < len(asked) < 20                         # a row of tiles, not the frame
        assert np.allclose(out[95:105], 0.75)              # blended across overlaps, no seam
        assert out[:95].min() == 1.0 and out[105:].max() == 0.0

    def test_an_object_in_front_is_given_to_vitmatte_as_itself(self):
        h, w = 64, 64
        t = np.zeros((h, w), np.float32)
        t[:, :28] = 1.0
        t[:, 28:36] = 0.5
        given = []

        def run(x):
            given.append(x[0, 3, 0, 0])                    # the split's channel, at a sure pixel of the object
            return np.full((1, 1, x.shape[2], x.shape[3]), 0.25, np.float32)

        out = edges.vitmatte(np.full((h, w, 3), 0.5, np.float32), t, run=run, front=True)
        assert given == [1.0]
        assert np.allclose(out[:, 28:36], 0.25)             # its answer, not turned round
        assert out[:, :28].min() == 1.0 and out[:, 36:].max() == 0.0

    def test_modnet_reads_a_crop_round_the_people_and_fills_only_the_band(self):
        h, w = 200, 300
        t = np.zeros((h, w), np.float32)
        t[50:150, 100:200] = 1.0
        t[45:55, 100:200] = 0.5
        seen = []

        def run(x):
            seen.append(x.shape)
            return np.full((1, 1, x.shape[2], x.shape[3]), 0.4, np.float32)

        out = edges.modnet(np.full((h, w, 3), 0.5, np.float32), t, run=run)
        assert seen and max(seen[0][2:]) == edges.MODNET_SIZE
        assert np.allclose(out[46:54, 120], 0.4)
        assert out[100, 150] == 1.0 and out[100, 20] == 0.0


class TestLightShare:
    def _edge(self, sky=0.9, roof=0.04, a=0.5):
        """A bright sky above a dark roof, with a row of pixels half of each."""
        lin = np.zeros((80, 60, 3), np.float32)
        lin[:40] = sky
        lin[40:] = roof
        alpha = np.zeros((80, 60), np.float32)
        alpha[:40] = 1.0
        alpha[40] = a
        lin[40] = a * sky + (1 - a) * roof
        from adjust.render import encode

        return np.clip(encode(lin), 0, 1), alpha, lin

    def test_a_half_sky_pixel_has_most_of_its_light_from_the_sky(self):
        _, alpha, lin = self._edge()
        share = edges.light_share(lin, alpha, 4)
        assert share[40, 30] > 0.9
        assert share[10, 30] == 1.0 and share[70, 30] == 0.0

    def test_darkening_by_the_share_darkens_exactly_the_skys_part(self):
        sky, roof, a, k = 0.9, 0.04, 0.5, 2 ** -1.3
        _, alpha, lin = self._edge(sky, roof, a)
        share = edges.light_share(lin, alpha, 4)
        p = lin[40, 30]
        truth = a * sky * k + (1 - a) * roof
        by_share = p * (1 + share[40, 30] * (k - 1))
        by_alpha = p * (1 + alpha[40, 30] * (k - 1))
        assert abs(by_share - truth).max() < 0.02
        assert abs(by_alpha - truth).max() > 0.1          # the pale line round a roof


SKY = (0.45, 0.6, 0.9)
LEAF = (0.9, 0.6, 0.15)


def _canopy():
    """A blue sky over an orange tree (rows 40 on) with a hole of sky in it,
    the sky seen down its left side to row 120, a blue coat under the tree and
    a sky-coloured trunk below the sky's lowest row; and the split, the hole
    taken for tree."""
    rgb = np.empty((200, 160, 3), np.float32)
    rgb[:] = LEAF
    rgb[:40] = SKY
    rgb[:120, :20] = SKY                 # the sky beside the tree
    rgb[70:90, 70:90] = SKY              # the hole
    rgb[170:190, 20:40] = SKY            # the coat
    rgb[140:200, 100:110] = SKY          # the trunk
    chosen = _half(200, 160, 40)
    chosen[:120, :20] = 1.0
    t = edges.trimap(chosen, 3)
    plants = np.zeros((200, 160), np.float32)
    plants[40:200, 20:] = 1.0
    plants[160:200, :60] = 0.0           # the coat's wearer is not a plant
    return rgb, t, plants


class TestHoles:
    def test_sky_seen_through_the_leaves_is_found(self):
        rgb, t, plants = _canopy()
        out = edges.holes(rgb, t, 3, plants)
        assert t[80, 80] == 0.0 and out[80, 80] == 1.0          # the hole's middle is sky
        assert out[69, 80] == 0.5 and out[90, 80] == 0.5        # its rim is unsure
        assert out[120, 40] == 0.0                              # the leaves stay land

    def test_nothing_outside_the_plants_or_below_the_sky_is_taken(self):
        rgb, t, plants = _canopy()
        assert edges.holes(rgb, t, 3, plants)[180, 30] == 0.0  # the coat
        assert edges.holes(rgb, t, 3, plants)[170, 105] == 0.0  # the trunk, below the sky
        plants[60:100, 60:100] = 0.0                            # a pale wall, not a tree
        assert edges.holes(rgb, t, 3, plants)[80, 80] == 0.0
        assert edges.holes(rgb, t, 3, None) is t


class TestRecomposed:
    def _scene(self):
        """Leaf left, sky right, a column of pixels half each between."""
        h, w = 40, 60
        shown = np.empty((h, w, 3), np.float32)
        shown[:, :30] = LEAF
        shown[:, 31:] = SKY
        shown[:, 30] = 0.5 * np.array(LEAF) + 0.5 * np.array(SKY)
        matte = np.zeros((h, w), np.float32)
        matte[:, 31:] = 1.0
        matte[:, 30] = 0.5
        return shown, matte

    def test_an_edge_pixel_is_its_two_sides_finished_apart(self):
        shown, matte = self._scene()
        green = np.array((0.1, 0.4, 0.1), np.float32)
        enc = shown.copy()
        enc[:, 31:] = green                                       # the sky turned green
        enc[:, 30] = (0.6, 0.2, 0.6)                              # its edge turned purple, whole
        out = edges.recomposed(enc, shown, matte)
        want = 0.5 * np.array(LEAF) + 0.5 * green
        assert np.abs(out[20, 30] - want).max() < 0.02
        assert np.array_equal(out[:, :30], enc[:, :30]) and np.array_equal(out[:, 31:], enc[:, 31:])

    def test_what_is_read_from_the_picture_is_kept(self):
        shown, matte = self._scene()
        kept = {}
        first = edges.recomposed(shown.copy(), shown, matte, kept)
        assert kept["mix"]
        again = edges.recomposed(shown.copy(), np.zeros_like(shown), matte, kept)
        assert np.array_equal(first, again)

    def test_a_mask_that_changes_colour_has_its_edge_recomposed(self, monkeypatch):
        from adjust import render

        shown, matte = self._scene()
        frame = LinearFrame(np.full(shown.shape, 0.3, np.float32))
        monkeypatch.setattr(segment, "whole_matte", lambda frame, kind, person=None, areas=None: matte)
        seen = []
        monkeypatch.setattr(edges, "recomposed", lambda enc, shown, m, kept=None: seen.append(kept) or enc)
        enc = np.zeros_like(shown)
        render._edges_recomposed(frame, enc, [{"kind": "sky", "exposure": -1.0}])
        assert not seen                                           # light only: its share is right
        render._edges_recomposed(frame, enc, [{"kind": "sky", "hue": -80}])
        render._edges_recomposed(frame, enc, [{"kind": "sky", "hue": -60}])
        assert len(seen) == 2 and seen[0] is seen[1]              # kept between renders

    def test_an_object_mask_that_changes_colour_has_its_edge_recomposed(self, monkeypatch):
        from adjust import objects, render

        shown, matte = self._scene()
        frame = LinearFrame(np.full(shown.shape, 0.3, np.float32))
        asked = []
        monkeypatch.setattr(objects, "whole_matte", lambda frame, matte_id: asked.append(matte_id) or matte)
        seen = []
        monkeypatch.setattr(edges, "recomposed", lambda enc, shown, m, kept=None: seen.append(kept) or enc)
        render._edges_recomposed(frame, np.zeros_like(shown), [{"kind": "object", "matte": "ab" * 16, "tint": 40}])
        assert asked == ["ab" * 16] and len(seen) == 1


class TestRefine:
    def test_without_its_model_a_selection_is_kept_as_chosen(self, tmp_path, monkeypatch):
        monkeypatch.setattr(edges, "_models_dir", str(tmp_path))

        def no_network(spec, target):
            raise ModelsUnavailable("offline")

        monkeypatch.setattr(edges, "_download", no_network)
        monkeypatch.setattr(edges, "_failed", {})
        rough = _half()
        frame = LinearFrame(np.full((120, 160, 3), 0.3, np.float32))
        assert edges.refine(frame, "sky", rough) is rough

    def test_a_selection_with_nothing_or_everything_is_not_redrawn(self):
        frame = LinearFrame(np.full((20, 20, 3), 0.3, np.float32))
        nothing, everything = np.zeros((20, 20), np.float32), np.ones((20, 20), np.float32)
        assert edges.refine(frame, "sky", nothing) is nothing
        assert edges.refine(frame, "sky", everything) is everything
        assert edges.refine(frame, "subject", _half()) is not None

    def test_the_sky_and_everyone_are_redrawn_and_one_person_is_read_from_everyone(self, monkeypatch):
        called = []

        def edged(frame, kind, rough):
            called.append(kind)
            return rough * 0.5

        monkeypatch.setattr(edges, "edged", edged)
        rgb = np.full((60, 90, 3), 0.2, np.float32)
        frame = LinearFrame(rgb)
        frame._mattes["_rgb8"] = (rgb * 255).astype(np.uint8)
        monkeypatch.setattr(segment, "_rough", lambda kind, rgb8, kept=None: np.ones((8, 8), np.float32))
        monkeypatch.setattr(segment, "_people_by_sam", lambda frame: None)
        monkeypatch.setattr(segment, "face_boxes", lambda frame: [(0.4, 0.1, 0.2, 0.2)])
        assert segment.matte(frame, "sky").max() == pytest.approx(0.5, abs=0.01)
        segment.matte(frame, "people")
        segment.matte(frame, "people", 1)
        assert called == ["sky", "people"]


KEY = ("D:/Pictures/IMG_0001.DNG", 111, 222, None)


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """A store of edges in a folder of its own, and a stand-in that draws an edge
    (the left third chosen) at the size of the frame it is given."""
    edges.store(str(tmp_path / "edges"))
    monkeypatch.setattr(edges, "_queued", {})
    monkeypatch.setattr(edges, "_rough_frames", [])
    drawn = []

    def draw(frame, kind, rough, whole=None):
        whole = whole if whole is not None else frame
        h, w = whole.rgb.shape[:2]
        drawn.append((kind, w, h))
        out = np.zeros((h, w), np.float32)
        out[:, : w // 3] = 1.0
        return out

    monkeypatch.setattr(edges, "_drawn", draw)
    yield drawn
    edges.store(None)


def _frame_of(w, h, scale=1.0, key=KEY):
    frame = LinearFrame(np.full((h, w, 3), 0.3, np.float32), scale=scale, source_key=key)
    return frame


class TestKept:
    def test_drawn_once_at_full_size_and_shrunk_for_every_smaller_frame(self, kept):
        full = edges.edged(_frame_of(600, 400), "sky", _half())
        assert kept == [("sky", 600, 400)] and full.shape == (400, 600)
        small = edges.edged(_frame_of(150, 100, scale=0.25), "sky", _half())
        assert kept == [("sky", 600, 400)]                  # not drawn again
        assert small.shape == (100, 150)
        assert small[:, :49].min() > 0.99 and small[:, 51:].max() < 0.01

    def test_kept_on_disk_for_the_next_run(self, kept, tmp_path):
        edges.edged(_frame_of(300, 200), "sky", _half())
        assert list((tmp_path / "edges").rglob("*.png"))
        edges.store(str(tmp_path / "edges"))                 # a new run: nothing in memory
        edges.edged(_frame_of(300, 200), "sky", _half())
        assert len(kept) == 1

    def test_a_changed_file_or_another_selection_is_drawn_again(self, kept):
        edges.edged(_frame_of(300, 200), "sky", _half())
        edges.edged(_frame_of(300, 200, key=KEY[:1] + (112,) + KEY[2:]), "sky", _half())
        edges.edged(_frame_of(300, 200), "people", _half())
        assert len(kept) == 3

    def test_a_smaller_frame_waits_for_the_whole_photograph(self, kept, monkeypatch):
        monkeypatch.setattr(edges, "_whole_frame", lambda frame: _frame_of(600, 400))
        m = edges.edged(_frame_of(150, 100, scale=0.25), "sky", _half())
        assert kept == [("sky", 600, 400)] and m.shape == (100, 150)

    def test_the_develop_view_has_the_rough_edge_until_the_whole_one_is_drawn(self, kept, monkeypatch):
        import threading

        go = threading.Event()

        def whole(frame):
            go.wait(5)
            return _frame_of(600, 400)

        monkeypatch.setattr(edges, "_whole_frame", whole)
        frame = _frame_of(150, 100, scale=0.25)
        rough = np.zeros((10, 15), np.float32)
        rough[:, :8] = 1.0
        frame._mattes["_rgb8"] = np.zeros((100, 150, 3), np.uint8)
        monkeypatch.setattr(segment, "_model_matte", lambda f, kind: rough)
        with edges.impatient():
            first = segment.matte(frame, "sky")
        assert first is rough and edges.working(KEY[0])
        go.set()
        for _ in range(200):
            if not edges.working(KEY[0]):
                break
            threading.Event().wait(0.02)
        assert not edges.working(KEY[0])
        with edges.impatient():
            then = segment.matte(frame, "sky")
        assert then.shape == (100, 150) and then[:, 51:].max() < 0.01

    def test_a_photograph_that_cannot_be_read_again_keeps_the_rough_edge(self, kept, monkeypatch):
        monkeypatch.setattr(edges, "_whole_frame", lambda frame: None)
        rough = _half()
        assert edges.edged(_frame_of(150, 100, scale=0.25), "sky", rough) is rough
        assert not kept


class TestObjects:
    def test_each_kept_object_has_its_own_edge_drawn_at_full_size(self, kept, monkeypatch):
        from adjust import objects

        stored = {"aa" * 16: _half(), "bb" * 16: _half(edge=40)}
        monkeypatch.setattr(objects, "load", lambda matte_id: stored.get(matte_id))
        frame = _frame_of(600, 400)
        first = objects.whole_matte(frame, "aa" * 16)
        assert kept == [("object", 600, 400)] and first.shape == (400, 600)
        assert objects.whole_matte(frame, "aa" * 16) is first          # kept on the frame
        objects.whole_matte(frame, "bb" * 16)
        assert len(kept) == 2                                          # another object, another edge
        objects.whole_matte(_frame_of(150, 100, scale=0.25), "aa" * 16)
        assert len(kept) == 2                                          # a smaller frame shrinks it
        assert objects.whole_matte(frame, "cc" * 16) is None           # not here: reaches nothing

    def test_the_develop_view_has_the_kept_object_until_its_edge_is_drawn(self, kept, monkeypatch):
        import threading

        from adjust import objects

        go = threading.Event()

        def whole(frame):
            go.wait(5)
            return _frame_of(600, 400)

        rough = _half()
        monkeypatch.setattr(edges, "_whole_frame", whole)
        monkeypatch.setattr(objects, "load", lambda matte_id: rough)
        frame = _frame_of(150, 100, scale=0.25)
        with edges.impatient():
            assert objects.whole_matte(frame, "aa" * 16) is rough
        assert edges.working(KEY[0])
        go.set()
        for _ in range(200):
            if not edges.working(KEY[0]):
                break
            threading.Event().wait(0.02)
        with edges.impatient():
            then = objects.whole_matte(frame, "aa" * 16)
        assert then is not rough and then.shape == (100, 150)


def test_a_real_sky_edge_is_drawn_when_the_models_are_here():
    from config import load_config

    models = load_config().models_dir
    segment.configure(models)
    edges.configure(models)
    if not (segment.available("sky") and edges.available("vitmatte")):
        pytest.skip("the sky and edge models are not downloaded here")
    h, w = 240, 360
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[:120] = (0.25, 0.45, 0.9)
    rgb[120:] = (0.06, 0.08, 0.03)
    rng = np.random.default_rng(5)
    rgb[120:] += 0.04 * rng.random((120, w, 3)).astype(np.float32)
    m = segment.matte(LinearFrame(rgb), "sky")
    assert m.shape == (h, w)
    assert m[30, 30] > 0.9 and m[200, 30] < 0.1
    # The edge where the picture's is, a pixel or two wide.
    assert m[116:118].min() > 0.9 and m[122:124].max() < 0.1
