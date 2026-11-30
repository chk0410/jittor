"""model_zoo re-exports the real hub providers, including progress behavior."""
import io
import pytest
import torch
from torch.utils.model_zoo import load_url, tqdm
from tqdm import tqdm as real_tqdm
from tqdm.std import TqdmKeyError


def test_progress_provider_is_the_real_tqdm_class():
    assert tqdm is real_tqdm
    assert torch.hub.tqdm is real_tqdm


def test_progress_iteration_update_and_close_are_real():
    output = io.StringIO()
    with tqdm(range(3), file=output, mininterval=0, miniters=1) as progress:
        assert list(progress) == [0, 1, 2]
        assert progress.n == 3
    assert '3/3' in output.getvalue()
    assert progress.disable


def test_model_zoo_loader_is_hub_loader_and_reads_real_cached_tensor(tmp_path):
    assert load_url is torch.hub.load_state_dict_from_url
    torch.save({'weight': torch.tensor([1.0, 2.0], device='cpu')}, tmp_path/'weights.pt')
    result = load_url('https://unused.invalid/weights.pt', model_dir=str(tmp_path),
                      map_location='cpu', weights_only=True)
    assert result['weight'].tolist() == [1.0, 2.0]


def test_real_progress_keeps_provider_errors():
    with pytest.raises(TqdmKeyError):
        tqdm(total=1, unknown_progress_option=True)
