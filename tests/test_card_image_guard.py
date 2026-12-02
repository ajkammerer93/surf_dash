"""Tests for the guards against posting a blank card to Instagram.

What happened on 2026-12-02: the site moved from Render to a self-hosted
container with no fonts installed. _load_og_font silently fell back to Pillow's
10px bitmap default, every card rendered as a dark panel with microscopic text,
and the highlight card was published that way. Nothing failed, so nothing
stopped it.

Two guards now stand in the way, and these tests hold both:
  1. The fonts ship in the repo, and a missing font is an error (a 500 from the
     card route) rather than a quiet fallback.
  2. scripts/instagram_publish.py fetches every image before posting it and
     refuses one that is the wrong shape or reads as blank.
"""
import importlib.util
import io
import os
import sys
from unittest.mock import patch

import pytest

import app as app_module
from app import app
from tests.test_accuracy_card import stats_file  # noqa: F401  (fixture)
import tests.test_seo as seo_tests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c


@pytest.fixture
def publisher():
    spec = importlib.util.spec_from_file_location(
        'instagram_publish', os.path.join(ROOT, 'scripts', 'instagram_publish.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HIGHLIGHT = {
    'kind': 'highlight', 'highlight': 'biggest-seas', 'date': 'Dec 2',
    'observed': '2026-12-02T20:56Z', 'n_stations': 213,
    'head': ['Biggest seas', 'on coasts we forecast'],
    'value': '17.1', 'unit': 'ft',
    'label': 'SIGNIFICANT WAVE HEIGHT, MEASURED',
    'note': ('Significant wave height is the average of the highest third. '
             'Individual waves run larger.'),
    'tiles': [('13 s', 'dominant period'), ('65F', 'water temp'),
              ('20:56Z', 'observed')],
    'station': {'id': '46219', 'lat': 33.2, 'lon': -119.9,
                'name': 'San Nicolas Island, CA (067)'},
    'caption': 'Biggest seas on coasts we forecast - Dec 2',
    'image_url': 'https://freesurfforecast.com/social/highlight.jpg',
    'story_image_url': 'https://freesurfforecast.com/social/highlight-story.jpg',
}


def _spectrum():
    """Two swells, 13 s over 10 s: the shape of the card that went out."""
    import math
    pts = [(p, math.exp(-((p - 13) / 1.5) ** 2)
            + 0.4 * math.exp(-((p - 10) / 1.0) ** 2))
           for p in [x / 2 for x in range(8, 46)]]
    return {'points': pts, 'peak': (13.0, 1.0), 'second': (10.0, 0.4)}


def _font_less(kind, size):
    """What every card was drawn with on 2026-12-02."""
    from PIL import ImageFont
    return ImageFont.load_default()


class _Resp:
    def __init__(self, data, status=200, ctype='image/jpeg'):
        self.content = data
        self.status_code = status
        self.headers = {'Content-Type': ctype}


def _serving(data, **kw):
    return lambda url, timeout=None: _Resp(data, **kw)


def _jpeg(img):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return buf.getvalue()


# ===================================================================
# 1. FONTS
# ===================================================================

class TestBundledFonts:
    @pytest.mark.parametrize('kind', sorted(app_module._OG_FONT_FILES))
    def test_every_card_font_ships_in_the_repo(self, kind):
        path = app_module._og_font_candidates(kind)[0]
        assert path.startswith(os.path.join(ROOT, 'fonts')), path
        assert os.path.isfile(path), f'{path} is missing from the repo'

    def test_font_licence_ships_with_the_fonts(self):
        assert os.path.isfile(os.path.join(ROOT, 'fonts', 'LICENSE'))

    @pytest.mark.parametrize('kind', sorted(app_module._OG_FONT_FILES))
    def test_cards_render_on_a_host_with_no_system_fonts(self, kind, monkeypatch):
        """The exact state of the self-hosted container on 2026-12-01."""
        from PIL import ImageFont
        monkeypatch.setattr(app_module, '_SYSTEM_FONT_DIR', '/nonexistent/fonts')
        font = app_module._load_og_font(kind, 40)
        assert isinstance(font, ImageFont.FreeTypeFont)
        assert font.size == 40

    def test_no_font_anywhere_is_an_error_not_a_fallback(self, monkeypatch):
        monkeypatch.setattr(app_module, '_FONT_DIR', '/nonexistent/a')
        monkeypatch.setattr(app_module, '_SYSTEM_FONT_DIR', '/nonexistent/b')
        with pytest.raises(app_module.CardFontUnavailable):
            app_module._load_og_font('sans_bold', 40)

    @pytest.mark.parametrize('path', ['/social/highlight.jpg',
                                      '/social/highlight-story.jpg'])
    def test_card_route_fails_instead_of_serving_a_font_less_card(
            self, client, monkeypatch, path):
        """A 500 is what stops Instagram: its media fetch fails and the post
        never goes up. A 200 with a blank picture is what got published."""
        monkeypatch.setattr(app_module, '_FONT_DIR', '/nonexistent/a')
        monkeypatch.setattr(app_module, '_SYSTEM_FONT_DIR', '/nonexistent/b')
        with app_module._cache_lock:
            app_module._cache.pop('social:highlight:auto', None)
        with patch('app._highlight_card_data', return_value=dict(HIGHLIGHT)):
            r = client.get(path)
        with app_module._cache_lock:
            app_module._cache.pop('social:highlight:auto', None)
        assert r.status_code == 500


# ===================================================================
# 2. THE PUBLISHER'S IMAGE CHECK
# ===================================================================

class TestImageCheckRejects:
    @pytest.mark.parametrize('story', [False, True])
    @pytest.mark.parametrize('with_spectrum', [False, True])
    def test_the_card_that_went_out_blank(self, publisher, story, with_spectrum):
        # The spectrum plot and the map still draw without fonts, so the
        # version with a spectrum is the hardest blank card to catch.
        card = dict(HIGHLIGHT, spectrum=_spectrum() if with_spectrum else None)
        with patch('app._load_og_font', _font_less):
            data = app_module._render_highlight_card(
                card, fmt='JPEG', story=story)
        with pytest.raises(publisher.CardImageRejected, match='looks blank'):
            publisher.check_card_image('u', story=story, get=_serving(data))

    def test_an_empty_canvas(self, publisher):
        from PIL import Image
        data = _jpeg(Image.new('RGB', (1080, 1350), (10, 10, 10)))
        with pytest.raises(publisher.CardImageRejected, match='looks blank'):
            publisher.check_card_image('u', get=_serving(data))

    def test_the_wrong_shape(self, publisher):
        """A feed card handed over as the story would be letterboxed."""
        data = app_module._render_highlight_card(dict(HIGHLIGHT), fmt='JPEG')
        with pytest.raises(publisher.CardImageRejected, match='expected 1080x1920'):
            publisher.check_card_image('u', story=True, get=_serving(data))

    def test_a_server_error(self, publisher):
        with pytest.raises(publisher.CardImageRejected, match='HTTP 500'):
            publisher.check_card_image('u', get=_serving(b'', status=500))

    def test_a_png(self, publisher):
        data = app_module._render_highlight_card(dict(HIGHLIGHT), fmt='PNG')
        with pytest.raises(publisher.CardImageRejected, match='not image/jpeg'):
            publisher.check_card_image('u', get=_serving(data, ctype='image/png'))

    def test_an_html_error_page_labelled_as_a_jpeg(self, publisher):
        with pytest.raises(publisher.CardImageRejected, match='does not decode'):
            publisher.check_card_image(
                'u', get=_serving(b'<html>Bad gateway</html>'))

    def test_fails_closed_without_pillow(self, publisher, monkeypatch):
        monkeypatch.setitem(sys.modules, 'PIL', None)
        with pytest.raises(publisher.CardImageRejected, match='Pillow'):
            publisher.check_card_image('u', get=_serving(b''))


class TestImageCheckPasses:
    """The floor must sit well below every real card, or a quiet day's card
    would be held back for looking sparse."""

    @pytest.mark.parametrize('story', [False, True])
    def test_highlight_card(self, publisher, story):
        for extra in ({}, {'tiles': []}, {'spectrum': _spectrum()}):
            data = app_module._render_highlight_card(
                dict(HIGHLIGHT, **extra), fmt='JPEG', story=story)
            ink = publisher.check_card_image('u', story=story, get=_serving(data))
            assert ink > 2 * publisher.MIN_INK_FRACTION

    @pytest.mark.parametrize('path,story', [
        ('/social/daily/virginia-coast.jpg', False),
        ('/social/story/virginia-coast.jpg', True),
    ])
    def test_regional_card(self, publisher, client, path, story):
        r = seo_tests.TestSocialCards()._with_fake_upstream(client, path)
        assert r.status_code == 200
        ink = publisher.check_card_image('u', story=story, get=_serving(r.data))
        assert ink > 2 * publisher.MIN_INK_FRACTION

    @pytest.mark.parametrize('path,story', [
        ('/social/accuracy.jpg', False),
        ('/social/accuracy-story.jpg', True),
    ])
    def test_accuracy_card(self, publisher, client, stats_file, path, story):  # noqa: F811
        r = client.get(path)
        assert r.status_code == 200
        ink = publisher.check_card_image('u', story=story, get=_serving(r.data))
        assert ink > 2 * publisher.MIN_INK_FRACTION


# ===================================================================
# 3. A REJECTED CARD IS NEVER PUBLISHED
# ===================================================================

class TestRejectedCardIsNotPosted:
    def _run(self, publisher, monkeypatch, bad):
        posted = []
        monkeypatch.setenv('IG_USER_ID', '1')
        monkeypatch.setenv('IG_ACCESS_TOKEN', 't')
        monkeypatch.setattr(publisher, 'fetch_card',
                            lambda *a, **k: dict(HIGHLIGHT))

        def check(url, story=False, get=None):
            if url in bad:
                raise publisher.CardImageRejected('looks blank')
            return 0.05

        monkeypatch.setattr(publisher, 'check_card_image', check)
        monkeypatch.setattr(publisher, 'publish',
                            lambda uid, tok, url, cap, story=False:
                            posted.append(url) or 'media-id')
        monkeypatch.setattr(sys, 'argv', ['instagram_publish.py', '--highlight'])
        with pytest.raises(SystemExit) as exc:
            publisher.main()
        return posted, exc.value.code

    def test_blank_feed_card_posts_nothing_and_fails_the_run(
            self, publisher, monkeypatch):
        posted, code = self._run(publisher, monkeypatch, {HIGHLIGHT['image_url']})
        assert posted == []
        assert code == 1

    def test_blank_story_holds_back_the_feed_card_too(self, publisher, monkeypatch):
        posted, code = self._run(publisher, monkeypatch,
                                 {HIGHLIGHT['story_image_url']})
        assert posted == []
        assert code == 1

    def test_good_cards_still_post(self, publisher, monkeypatch):
        posted, code = self._run(publisher, monkeypatch, set())
        assert posted == [HIGHLIGHT['image_url'], HIGHLIGHT['story_image_url']]
        assert code == 0
