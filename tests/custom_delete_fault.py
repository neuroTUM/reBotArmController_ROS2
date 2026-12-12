from motorbridge import Controller
import time

with Controller.from_dm_serial("/dev/ttyACM0", 921600) as ctrl:
    motor = ctrl.add_damiao_motor(0x04, 0x14, "4310")

    motor.clear_error()
    time.sleep(0.2)

    motor.request_feedback()
    time.sleep(0.2)
    ctrl.poll_feedback_once()

    state = motor.get_state()
    print("Motor 4 Status:", state.status_code if state else "Keine Antwort")
