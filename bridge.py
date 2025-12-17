#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import serial

class ArduinoBridge(Node):
    def __init__(self):
        super().__init__('arduino_bridge')

        self.subscription = self.create_subscription(
            String,
            '/action',
            self.callback,
            10
        )

        self.ser0 = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        # self.ser1 = serial.Serial('/dev/ttyACM1', 9600, timeout=1)

        self.get_logger().info('Arduino bridge started')

    def callback(self, msg):
        data = msg.data
        self.get_logger().info(f'Received: {data}')
        self.ser0.write((data + '\n').encode('utf-8'))
        # self.ser1.write((data + '\n').encode('utf-8'))

def main(args=None):
    rclpy.init(args=args)
    node = ArduinoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.ser0.close()
        # node.ser1.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
