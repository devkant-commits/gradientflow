from app import training


def test_network_learns():
    s = training.create(2, [8, 8], 1, 'moons')
    before = training.snapshot(s)
    training.train(s, 40, 0.3)
    after = training.snapshot(s)
    assert after['loss'] < before['loss'] * 0.7
    assert after['accuracy'] >= 0.8
    assert len(after['grid']) == training.GRID ** 2
