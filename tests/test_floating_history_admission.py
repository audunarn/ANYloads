import pickle
import numpy as np
import pytest
from test_floating_history import make,payload_of,BINDING_KEYS
from anyloads.floating_history import ADMITTED_INTERVAL_KEY,FloatingCoupledLoadHistory


def bound_history(interval=(0.,.01)):
    return make(binding={**{k:f'{k}-id' for k in BINDING_KEYS},ADMITTED_INTERVAL_KEY:interval})[0]


def test_interval_survives_payload_pickle_and_selection_and_guards_direct_evaluation():
    h=bound_history()
    for copy in (h,pickle.loads(pickle.dumps(h)),FloatingCoupledLoadHistory.from_payload(payload_of(h))):
        assert np.isfinite(copy.evaluate(.005)).all()
        for t in (-.001,.0100001,1.96,np.nan):
            with pytest.raises(ValueError):copy.evaluate(t)
            with pytest.raises(ValueError):copy.evaluate_component(t,'pressure')
        with pytest.raises(ValueError,match='admitted interval'):copy.with_selection((1.96,),(1.96,1.96))
        with pytest.raises(ValueError,match='admitted interval'):copy.with_selection((),(0.,1.))
    with pytest.raises(ValueError,match='admitted interval'):
        FloatingCoupledLoadHistory.from_payload(payload_of(h),times=[1.96],selected_window=[1.96,1.96])


@pytest.mark.parametrize('interval',[(1.,0.),(0.,np.nan),(0.,np.inf),(0.,),[], '01'])
def test_invalid_admission_binding_refuses(interval):
    with pytest.raises(ValueError,match='admitted'):bound_history(interval)


def test_legacy_neutral_histories_without_binding_retain_finite_time_api():
    h,_=make()
    assert np.isfinite(h.evaluate(1e4)).all()
