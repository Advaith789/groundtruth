import pytest

from groundtruth.config import DB_PATH
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect


@pytest.fixture(scope="session")
def con():
    if not DB_PATH.exists():
        pytest.skip("database not built; run scripts/build_db.py")
    c = connect()
    yield c
    c.close()


@pytest.fixture(scope="session")
def cases(con):
    return load_cases(con)
