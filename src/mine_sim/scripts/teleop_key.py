#!/usr/bin/env python3
"""Game-style teleop window: hold W/S to drive, A/D to turn (combinations work), release everything to stop.

R/F: forward speed +/- 0.1 m/s   T/G: turn rate +/- 0.1 rad/s
The robot stops if this window loses focus. Publishes continuously (cmd_vel_timeout is 0.5 s).
"""
import tkinter as tk
import rclpy
from geometry_msgs.msg import TwistStamped


class Teleop:
    def __init__(self):
        rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
        self.node = rclpy.create_node('teleop_key')
        self.pub = self.node.create_publisher(TwistStamped, '/a200_0000/cmd_vel', 10)
        self.speed, self.turn = 0.5, 0.5
        self.pressed, self.pending = set(), {}
        self.root = tk.Tk()
        self.root.title('mine teleop - keep this window focused')
        self.label = tk.Label(self.root, font=('monospace', 14), justify='left', padx=20, pady=20)
        self.label.pack()
        self.root.bind('<KeyPress>', self.on_press)
        self.root.bind('<KeyRelease>', self.on_release)
        self.root.bind('<FocusOut>', lambda e: self.pressed.clear())
        self.root.protocol('WM_DELETE_WINDOW', self.quit)
        self.root.after(50, self.loop)

    def on_press(self, e):
        k = e.keysym.lower()
        if k in self.pending:                 # X auto-repeat sends release+press pairs; ignore them
            self.root.after_cancel(self.pending.pop(k))
        if k in 'wasd' and len(k) == 1:
            self.pressed.add(k)
        elif k in ('r', 'f'):
            self.speed = min(1.0, max(0.1, round(self.speed + (0.1 if k == 'r' else -0.1), 1)))
        elif k in ('t', 'g'):
            self.turn = min(1.0, max(0.1, round(self.turn + (0.1 if k == 't' else -0.1), 1)))

    def on_release(self, e):
        k = e.keysym.lower()
        self.pending[k] = self.root.after(60, lambda: (self.pressed.discard(k), self.pending.pop(k, None)))

    def loop(self):
        p = self.pressed
        v = self.speed * (('w' in p) - ('s' in p))
        w = self.turn * (('a' in p) - ('d' in p))
        msg = TwistStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.pub.publish(msg)
        rclpy.spin_once(self.node, timeout_sec=0)
        self.label.config(text=f'W/S forward/back   A/D turn   release = stop\n'
                               f'R/F speed {self.speed:.1f} m/s   T/G turn {self.turn:.1f} rad/s\n\n'
                               f'now: forward {v:+.1f} m/s   turn {w:+.1f} rad/s')
        self.root.after(50, self.loop)

    def quit(self):
        self.pub.publish(TwistStamped())
        self.root.destroy()
        rclpy.shutdown()


if __name__ == '__main__':
    t = Teleop()
    try:
        t.root.mainloop()
    except KeyboardInterrupt:
        t.quit()
