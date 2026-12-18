"""P02 -- does a relative move past the travel limit raise, clamp, or go through?

``move_z_by`` and ``move_xy_by`` refuse a target past travel. A jog
(``start_jog``) is not probed here: it goes to the end of travel instead.
"""

from harness import check, run
from _lumascope.modules.exceptions import PositionOutOfRangeError
from _lumascope.modules.lumascope_api.motion import MOTOR_POSITION_LIMIT


def body(s):
    m = s.scope.motion
    m.home('ALL')
    print('MOTOR_POSITION_LIMIT =', MOTOR_POSITION_LIMIT, flush=True)
    print('Z travel limits =', m.axis_limits('Z'), flush=True)

    m.move_z(2000.0)
    zmax = m.axis_limits('Z').max_um

    # a relative move well past the travel ceiling but inside the safety limit
    over = zmax + 5000.0
    outcome = None
    try:
        m.move_z_by(over - 2000.0)
        outcome = 'accepted'
    except PositionOutOfRangeError as e:
        outcome = f'raised: {e}'
    landed = m.get_current_position('Z')
    print(
        f'relative move of {over - 2000.0} um from 2000: outcome={outcome} landed={landed}',
        flush=True,
    )
    check(
        'relative move past the travel ceiling is refused (raises)',
        outcome != 'accepted',
        f'outcome={outcome} landed={landed}',
    )

    # beyond the SAFETY limit the relative path does raise
    try:
        m.move_z_by(MOTOR_POSITION_LIMIT + 1.0)
        check('relative move past MOTOR_POSITION_LIMIT raises', False, 'NO RAISE')
    except PositionOutOfRangeError as e:
        check(
            'relative move past MOTOR_POSITION_LIMIT raises naming the safety limit',
            e.bound == 'safety limit' and e.quantity == 'distance',
            str(e)[:90],
        )


run(body)
