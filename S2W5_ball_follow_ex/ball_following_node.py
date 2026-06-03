#!/usr/bin/env python3

import rospy
import json
from geometry_msgs.msg import Twist
from std_msgs.msg import String

class BallFollower:
    def __init__(self):
        rospy.init_node("ball_follower")

        # Publisher for robot velocity
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

        # Subscriber for YOLO metadata
        self.metadata_sub = rospy.Subscriber("/yolo/metadata", String, self.metadata_callback)

        # Screen width (replace with actual dimensions of your camera feed)
        self.screen_width = 640  # Default for a 640x480 camera
        self.center_region = (self.screen_width * 0.3, self.screen_width * 0.7)  # Middle third of the screen

        # Movement command and timeout
        self.twist = Twist()  # The latest Twist command to publish
        self.last_detection_time = None  # Timestamp of the last detection
        self.detection_timeout = 1.0  # Stop if no detection is received for 1 second

        # Publish Twist commands at a regular rate
        self.publish_rate = rospy.Rate(30)  # 30 Hz

    def calculate_center_x(self, box):
        """
        Calculate the x-coordinate of the center of a bounding box.
        """
        x_min, y_min, x_max, y_max = box
        return (x_min + x_max) / 2

    def calculate_area(self, box):
        """
        Calculate the area of a bounding box.
        """
        x_min, y_min, x_max, y_max = box
        return (x_max - x_min) * (y_max - y_min)

    def metadata_callback(self, msg):
        """
        Callback for YOLO metadata. Processes detections, selects the ball, and updates robot velocity.
        """
        try:
            # Deserialize JSON metadata
            metadata = json.loads(msg.data)

            # Check if there are detections
            detections = metadata.get("detections", [])
            if not detections:
                rospy.loginfo("No detections found.")
                self.stop_robot()
                return

            # Sort detections by confidence and size (area of bounding box)
            detections = sorted(
                detections,
                key=lambda d: (d["confidence"], self.calculate_area(d["box"])),
                reverse=True
            )

            # Pick the first detection (most confident and largest)
            best_detection = detections[0]

            # Extract the x position (center of the bounding box)
            ball_x = self.calculate_center_x(best_detection["box"])

            # Determine movement based on ball position
            if self.center_region[0] <= ball_x <= self.center_region[1]:
                # Ball is in the center region -> Stop rotating
                rospy.loginfo("Ball in center region. Stopping rotation.")
                self.twist.angular.z = 0.0
            elif ball_x < self.center_region[0]:
                # Ball is on the left -> Rotate clockwise
                rospy.loginfo("Ball on the left. Rotating clockwise.")
                self.twist.angular.z = 0.4
            else:
                # Ball is on the right -> Rotate counterclockwise
                rospy.loginfo("Ball on the right. Rotating counterclockwise.")
                self.twist.angular.z = -0.4

            # Update the last detection timestamp
            self.last_detection_time = rospy.Time.now()

        except Exception as e:
            rospy.logerr(f"Error processing metadata: {e}")
            self.stop_robot()

    def stop_robot(self):
        """
        Stop the robot by publishing a zero Twist message.
        """
        self.twist = Twist()  # Reset Twist command to zero
        self.cmd_pub.publish(self.twist)

    def publish_twist(self):
        """
        Continuously publish the latest Twist message at a fixed rate.
        If no detection is received within the timeout, stop the robot.
        """
        while not rospy.is_shutdown():
            # Check for detection timeout
            if self.last_detection_time:
                time_since_detection = (rospy.Time.now() - self.last_detection_time).to_sec()
                if time_since_detection > self.detection_timeout:
                    rospy.logwarn("No ball detected. Stopping the robot.")
                    self.stop_robot()
                    self.last_detection_time = None  # Reset detection timestamp

            # Publish the latest Twist command
            self.cmd_pub.publish(self.twist)

            # Sleep to maintain loop rate
            self.publish_rate.sleep()

    def run(self):
        rospy.loginfo("Ball follower node started.")
        self.publish_twist()


if __name__ == "__main__":
    try:
        ball_follower = BallFollower()
        ball_follower.run()
    except rospy.ROSInterruptException:
        pass
