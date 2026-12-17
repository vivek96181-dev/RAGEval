from app.services.experiments import comparable


def test_comparison():
    run = dict(status="completed", dataset_version="a", corpus_version="b")
    assert comparable([run, run])
    assert not comparable([run, dict(run, corpus_version="c")])
    assert not comparable([run, dict(run, dataset_version="c")])
    assert not comparable([run, dict(run, status="failed")])
