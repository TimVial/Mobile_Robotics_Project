from tdmclient import ClientAsync, aw

PROGRAM = """
onevent speed
    motor.left.target = event.args[0]
    motor.right.target = event.args[1]
"""


class Thymio:

    def __init__(self):
        self.client = ClientAsync()
        self.node = aw(self.client.wait_for_node())
        aw(self.node.lock())
        aw(self.node.register_events([("speed", 2)]))
        aw(self.node.compile(PROGRAM))
        aw(self.node.run())
        aw(self.node.wait_for_variables({"motor.left.speed", "motor.right.speed", "prox.horizontal"}))

    def read(self):
        self.client.process_waiting_messages()
        v = self.node.v
        return (v.motor.left.speed, v.motor.right.speed), list(v.prox.horizontal)

    def drive(self, left, right):
        self.node.send_send_events({"speed": [int(left), int(right)]})

    def close(self):
        self.drive(0, 0)
        aw(self.node.unlock())
