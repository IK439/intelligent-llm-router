import pytest

from main import main


@pytest.mark.asyncio
async def test_application_mock_execution(capsys):
    await main(live=False)

    output = capsys.readouterr().out

    assert "Model: lightweight" in output
    assert "Model: balanced" in output
    assert "Model: advanced" in output
