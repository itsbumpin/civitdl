import unittest

from helpers.sourcemanager import SourceManager
from civitdl.batch._metadata import Metadata, _MetadataFetcher
from requests import Session


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, stream=True):
        self.urls.append(url)
        if '/model-versions/' in url:
            return FakeResponse({'id': 456, 'modelId': 123})
        return FakeResponse({'id': 123, 'modelVersions': [{'id': 456}]})


class SourceManagerTest(unittest.TestCase):
    def test_parse_civitai_mirror_model_urls(self):
        ids = SourceManager().parse_src([
            'https://civitai.red/models/123/example?modelVersionId=456',
            'https://civitai.green/models/789/other-model',
        ])

        self.assertEqual(ids[0].host, 'civitai.red')
        self.assertEqual(ids[0].model_id, '123')
        self.assertEqual(ids[0].version_id, '456')
        self.assertEqual(ids[1].host, 'civitai.green')
        self.assertEqual(ids[1].model_id, '789')
        self.assertIsNone(ids[1].version_id)

    def test_parse_civitai_mirror_download_urls(self):
        ids = SourceManager().parse_src([
            'https://civitai.red/api/download/models/456',
            'https://civitai.green/api/download/models/789',
        ])

        self.assertEqual(ids[0].host, 'civitai.red')
        self.assertEqual(ids[0].version_id, '456')
        self.assertEqual(ids[1].host, 'civitai.green')
        self.assertEqual(ids[1].version_id, '789')

    def test_numeric_ids_keep_default_host(self):
        ids = SourceManager().parse_src(['123'])

        self.assertEqual(ids[0].host, 'civitai.com')
        self.assertEqual(ids[0].model_id, '123')

    def test_metadata_download_url_uses_source_host_for_mirrors(self):
        metadata = Metadata(nsfw_mode='0', max_images=0, session=Session())

        rewritten_url = metadata._Metadata__use_source_host(
            'https://civitai.com/api/download/models/456?type=Model',
            'civitai.red',
        )

        self.assertEqual(
            rewritten_url,
            'https://civitai.red/api/download/models/456?type=Model',
        )

    def test_metadata_download_url_matching_ignores_supported_mirror_host(self):
        metadata = Metadata(nsfw_mode='0', max_images=0, session=Session())

        self.assertTrue(metadata._Metadata__same_download_url(
            'https://civitai.com/api/download/models/456?type=Model',
            'https://civitai.green/api/download/models/456?type=Model',
        ))

    def test_metadata_fetch_uses_source_host(self):
        ids = SourceManager().parse_src([
            'https://civitai.green/api/download/models/456',
        ])
        session = FakeSession()

        _MetadataFetcher(ids[0].original, session).fetch(ids[0])

        self.assertEqual(session.urls, [
            'https://civitai.green/api/v1/model-versions/456',
            'https://civitai.green/api/v1/models/123',
        ])


if __name__ == '__main__':
    unittest.main()
