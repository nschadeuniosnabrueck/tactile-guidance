import numpy as np
from pybelt.belt_controller import (BeltConnectionState, BeltController,
                                    BeltControllerDelegate, BeltMode,
                                    BeltOrientationType,
                                    BeltVibrationTimerOption, BeltVibrationPattern)
from auto_connect import interactive_belt_connect, setup_logger
from resources.depth_navigation_functions import map_obstacles, check_obstacles_between_points, find_obstacle_target_point
import time


class Delegate(BeltControllerDelegate):
    pass

def connect_belt():
    """
    This function initializes a logger, creates a belt controller delegate, and attempts to connect to the bracelet.
    If the connection is successful, it sets the belt mode to APP mode.

    Returns:
        tuple: A tuple containing a boolean indicating the success of the connection and the belt controller instance.
               (True, belt_controller) if the connection is successful,
               (False, belt_controller) otherwise.
    """

    setup_logger()
    belt_controller_delegate = Delegate()
    belt_controller = BeltController(belt_controller_delegate)
    interactive_belt_connect(belt_controller)

    if belt_controller.get_connection_state() != BeltConnectionState.CONNECTED:
        print("Connection failed.")
        return False, belt_controller
    else:
        # Change belt mode to APP mode
        belt_controller.set_belt_mode(BeltMode.APP_MODE)
        return True, belt_controller


class BraceletController:

    def __init__(self, vibration_intensities={'bottom': 50, 'top': 50, 'left': 50, 'right': 50}):
        self.vibration_intensities = vibration_intensities
        self.searching = False
        self.prev_hand = None
        self.prev_target = None
        self.frozen_x, self.frozen_y, self.frozen_w, self.frozen_h = -1, -1, -1, -1
        self.frozen = False
        self.timer = 0
        self.vibrate = True
        self.is_inside = False
        self.is_touched = False
        self.obstacle_target = None
        self.roi_min_y = -1
        self.navigation_time = 'NA'
        self.freezing_time = 'NA'
        self.grasping_time = 'NA'
        self.last_search_cmd = 0.0

        # Delay / BLE resilience state
        self.state = 'idle'  # 'idle' | 'search' | 'guide' | 'move_back' | 'grasp'
        self.move_back_until = 0.0
        self.move_back_hold_until = 0.0
        self.last_hand_seen_t = 0.0
        self.last_guide_cmd_t = 0.0
        self.last_guide_ints = None

        # Tuning parameters (seconds)
        # 3 pulses * 300ms = 0.9s; re-trigger at 0.85s stays under experiment.py's
        # SIGNAL_EPISODE_GAP_S = 1.0 so sustained move-back stays a single episode.
        self.move_back_pulses = 3
        self.move_back_period_ms = 300
        self.move_back_cooldown_s = 0.85
        self.move_back_min_hold_s = 0.40
        self.hand_loss_grace_s = 0.60
        self.guidance_interval_s = 0.08
        self.search_interval_s = 3.0

    def _send_move_back(self, belt_controller, now):
        if not (belt_controller and self.vibrate):
            return
        # Let the active move-back pulse burst play out instead of cancelling it every frame
        if self.state == 'move_back' and now < self.move_back_until:
            return

        if self.state in ('guide', 'search'):
            belt_controller.stop_vibration()

        # Keep keyword args exact for experiment.py's gated_pulse move-back detector
        belt_controller.send_pulse_command(
            channel_index=1,
            orientation_type=BeltOrientationType.BINARY_MASK,
            orientation=0b101000,
            intensity=30,
            on_duration_ms=150,
            pulse_period=self.move_back_period_ms,
            pulse_iterations=self.move_back_pulses,
            series_period=5000,
            series_iterations=1,
            timer_option=BeltVibrationTimerOption.RESET_TIMER,
            exclusive_channel=False,
            clear_other_channels=False,
        )
        self.state = 'move_back'
        self.move_back_until = now + self.move_back_cooldown_s
        self.move_back_hold_until = now + self.move_back_min_hold_s
        self.last_guide_ints = None

    def _send_guidance(self, belt_controller, now, right_int, left_int, top_int, bot_int):
        if not (belt_controller and self.vibrate):
            return

        # Ignore brief ROI flicker immediately after triggering move-back
        if self.state == 'move_back' and now < self.move_back_hold_until:
            return

        if self.state in ('move_back', 'search'):
            belt_controller.stop_vibration()
            self.last_guide_ints = None

        ints = (int(right_int), int(left_int), int(top_int), int(bot_int))
        if self.state == 'guide':
            if now - self.last_guide_cmd_t < self.guidance_interval_s:
                return
            if self.last_guide_ints is not None and all(
                abs(a - b) <= 2 for a, b in zip(ints, self.last_guide_ints)
            ):
                return

        angles = (120, 45, 90, 60)
        for ch, (intensity, angle) in enumerate(zip(ints, angles)):
            belt_controller.send_vibration_command(
                channel_index=ch,
                pattern=BeltVibrationPattern.CONTINUOUS,
                intensity=intensity,
                orientation_type=BeltOrientationType.ANGLE,
                orientation=angle,
                pattern_iterations=None,
                pattern_period=100,
                pattern_start_time=0,
                exclusive_channel=False,
                clear_other_channels=False,
            )

        self.state = 'guide'
        self.last_guide_cmd_t = now
        self.last_guide_ints = ints

    def _stop_if_active(self, belt_controller, now, next_state='idle', force=False):
        if not (belt_controller and self.vibrate):
            self.state = next_state
            return
        # Do not cut off an active move-back burst unless forced (e.g., grasp)
        if not force and self.state == 'move_back' and now < self.move_back_until:
            return
        if self.state != 'idle' or force:
            belt_controller.stop_vibration()
        self.state = next_state
        self.last_guide_ints = None

    def choose_detection(self, bboxes, previous_bbox=None, hand=False, w=1920, h=1080):
        """
        Choose the best bounding box detection based on confidence, tracking ID, and distance.

        Args:
            bboxes (list): List of bounding boxes, where each bbox is a list [x, y, w, h, id, cls, conf].
            previous_bbox (list, optional): The previous bounding box [x, y, w, h, id, cls, conf]. Default is None.
            hand (bool, optional): Flag indicating if the detection is for a hand. Default is False.
            w (int, optional): Width of the image. Default is 1920.
            h (int, optional): Height of the image. Default is 1080.

        Returns:
            list: The chosen bounding box [x, y, w, h, id, cls, conf] or None if no suitable candidate is found.
        """
        # Hyperparameters
        track_id_weight = 1000
        exponential_weight = 2
        distance_weight = 100
        candidates = []

        for bbox in bboxes:  # x, y, w, h, id, cls, conf

            # bbox has to be within image dimensions
            if bbox[0] <= w and bbox[1] <= h:

                # confidence score
                confidence = bbox[6]  # in [0,1]
                confidence_score = exponential_weight**confidence - 1

                # tracking score
                current_track_id = bbox[4]
                previous_track_id = previous_bbox[4] if previous_bbox is not None else -1
                track_id_score = track_id_weight if current_track_id == previous_track_id else 1

                # distance score
                if previous_bbox is None:
                    distance = None
                    distance_inverted = 1
                else:
                    current_location = bbox[:2]
                    previous_location = previous_bbox[:2]
                    distance = np.linalg.norm(current_location - previous_location)
                    distance_inverted = 1 / distance if distance >= 100 else distance_weight

                # total score
                score = track_id_score * confidence_score * distance_inverted
                candidates.append(score)

            else:
                candidates.append(0)

        if len(candidates) == 0 and hand:
            return None
        if (self.is_inside or self.is_touched) and not hand:
            return bboxes[np.argmax(candidates)] if len(candidates) else previous_bbox
        else:
            return bboxes[np.argmax(candidates)] if len(candidates) else None

    def get_bb_bounds(self, BB):

        BB_x, BB_y, BB_w, BB_h = BB[:4]

        BB_right = BB_x + BB_w // 2
        BB_left = BB_x - BB_w // 2
        BB_top = BB_y - BB_h // 2
        BB_bottom = BB_y + BB_h // 2

        return BB_right, BB_left, BB_top, BB_bottom

    def get_intensity(self, handBB, targetBB, vibration_intensities, depth_img=None):
        """
        Calculate the vibration intensities for a wearable device based on the relative position and depth of the hand and target bounding boxes.

        Args:
            handBB (list or tuple): Bounding box coordinates for the hand in the format [x_center, y_center, width, height, ...].
            targetBB (list or tuple): Bounding box coordinates for the target in the format [x_center, y_center, width, height, ...].
            vibration_intensities (dict): Dictionary containing the maximum vibration intensities for each direction (keys: "top", "bottom", "left", "right").
            depth_img (numpy.ndarray, optional): Depth image used to calculate the depth intensity. Default is None.

        Returns:
            tuple: A tuple containing the calculated vibration intensities for the right, left, top, and bottom motors, and the depth intensity.
        """
        # Calculate angle
        xc_hand, yc_hand = handBB[:2]
        xc_target, yc_target = targetBB[:2]
        angle_radians = np.arctan2(yc_hand - yc_target, xc_target - xc_hand)  # inverted y-axis
        angle = np.degrees(angle_radians) % 360

        # Initialize motor intensities
        right_intensity = 0
        left_intensity = 0
        top_intensity = 0
        bottom_intensity = 0

        max_bottom_intensity, max_top_intensity, max_left_intensity, max_right_intensity = (
            vibration_intensities["bottom"],
            vibration_intensities["top"],
            vibration_intensities["left"],
            vibration_intensities["right"],
        )

        # Calculate motor intensities based on the angle (Octants)
        if 0 <= angle < 45:
            right_intensity = max_right_intensity
            top_intensity = (angle - 0) / 45 * max_top_intensity
        elif angle == 45:
            right_intensity = max_right_intensity
            top_intensity = max_top_intensity
        elif 45 < angle < 90:
            right_intensity = (90 - angle) / 45 * max_right_intensity
            top_intensity = max_top_intensity
        elif 90 <= angle < 135:
            top_intensity = max_top_intensity
            left_intensity = (angle - 90) / 45 * max_left_intensity
        elif angle == 135:
            top_intensity = max_top_intensity
            left_intensity = max_left_intensity
        elif 135 < angle < 180:
            top_intensity = (180 - angle) / 45 * max_top_intensity
            left_intensity = max_left_intensity
        elif 180 <= angle < 225:
            left_intensity = max_left_intensity
            bottom_intensity = (angle - 180) / 45 * max_bottom_intensity
        elif angle == 225:
            left_intensity = max_left_intensity
            bottom_intensity = max_bottom_intensity
        elif 225 < angle < 270:
            left_intensity = (270 - angle) / 45 * max_left_intensity
            bottom_intensity = max_bottom_intensity
        elif 270 <= angle < 315:
            bottom_intensity = max_bottom_intensity
            right_intensity = (angle - 270) / 45 * max_right_intensity
        elif angle == 315:
            bottom_intensity = max_bottom_intensity
            right_intensity = max_right_intensity
        elif 315 < angle <= 360:
            bottom_intensity = (360 - angle) / 45 * max_bottom_intensity
            right_intensity = max_right_intensity

        return int(right_intensity), int(left_intensity), int(top_intensity), int(bottom_intensity), 50

    def check_overlap(self, handBB, targetBB, frozen=False):
        """
        Check if the bounding box (BB) of the hand overlaps with the target bounding box.
        """
        hand_x, hand_y, hand_w, hand_h = handBB[:4]
        target_x, target_y, target_w, target_h = targetBB[:4]

        hand_right = hand_x + hand_w // 2
        hand_left = hand_x - hand_w // 2
        hand_top = hand_y - hand_h // 2
        hand_bottom = hand_y + hand_h // 2

        target_right = target_x + target_w // 2
        target_left = target_x - target_w // 2
        target_top = target_y - target_h // 2
        target_bottom = target_y + target_h // 2

        touched_left = hand_right >= target_left and hand_left <= target_left and hand_top <= target_bottom and hand_bottom >= target_top
        touched_right = hand_left <= target_right and hand_right >= target_right and hand_top <= target_bottom and hand_bottom >= target_top
        touched_top = hand_bottom >= target_top and hand_top <= target_top and hand_right >= target_left and hand_left <= target_right
        touched_bottom = hand_top <= target_bottom and hand_bottom >= target_bottom and hand_right >= target_left and hand_left <= target_right
        self.is_inside = hand_left >= target_left and hand_right <= target_right and hand_top >= target_top and hand_bottom <= target_bottom
        self.is_touched = touched_left or touched_right or touched_top or touched_bottom

        if self.is_touched or self.is_inside:
            frozen = True
            if (target_left <= hand_x <= target_right) and (target_top <= hand_y <= target_bottom):
                return True, target_x, target_y, target_w, target_h, frozen
            else:
                return False, target_x, target_y, target_w, target_h, frozen
        else:
            frozen = False
            return False, target_x, target_y, target_w, target_h, frozen

    def navigate_hand(self, belt_controller, bboxes, target_cls: str, hand_clss: list, depth_img, vibration_intensities=None, metric=False):
        """
        Function that navigates the hand to the target object. Handles cases when either hand or target is not detected.
        """
        if vibration_intensities is None:
            vibration_intensities = self.vibration_intensities

        now = time.time()
        overlapping = False

        # Filter for hand detections
        bboxes_hands = [detection for detection in bboxes if detection[5] in hand_clss]
        hand = self.choose_detection(bboxes_hands, self.prev_hand, hand=True)
        self.prev_hand = hand

        # Filter for target detections
        bboxes_objects = [detection for detection in bboxes if detection[5] == target_cls]
        target = self.choose_detection(bboxes_objects, self.prev_target, hand=False)
        self.prev_target = target

        if hand is not None:
            self.last_hand_seen_t = now

        if hand is not None and target is not None:

            # Save navigation start timestamp
            if self.navigation_time is None:
                self.navigation_time = now

            # Navigation without depth map
            if depth_img is None:
                if self.obstacle_target is not None and self.obstacle_target != target[:2]:
                    if self.roi_min_y > 5:
                        right_int, left_int, top_int, bot_int, depth_int = self.get_intensity(
                            hand, self.obstacle_target, vibration_intensities, depth_img
                        )
                    else:
                        print('Move back!')
                        self.searching = True
                        self._send_move_back(belt_controller, now)
                        return False, None
                else:
                    right_int, left_int, top_int, bot_int, depth_int = self.get_intensity(
                        hand, target, vibration_intensities
                    )

            # Navigation with depth map
            else:
                obstacles_mask = map_obstacles(hand, target, depth_img, metric)
                obstacles_between_hand_and_target = check_obstacles_between_points(hand, target, obstacles_mask, 1)

                if not obstacles_between_hand_and_target:
                    self.obstacle_target = None
                    right_int, left_int, top_int, bot_int, depth_int = self.get_intensity(
                        hand, target, vibration_intensities
                    )
                else:
                    self.obstacle_target, self.roi_min_y = find_obstacle_target_point(hand, target, obstacles_mask)
                    if self.roi_min_y > 5:
                        right_int, left_int, top_int, bot_int, depth_int = self.get_intensity(
                            hand, self.obstacle_target, vibration_intensities, depth_img
                        )
                    else:
                        print('Move back!')
                        self.searching = True
                        self._send_move_back(belt_controller, now)
                        return False, None

            # Check whether the hand is overlapping the target and freeze targetBB size if necessary
            frozenBB = [self.frozen_x, self.frozen_y, self.frozen_w, self.frozen_h]
            frozen_target = target

            if not self.frozen:
                overlapping, self.frozen_x, self.frozen_y, self.frozen_w, self.frozen_h, self.frozen = self.check_overlap(
                    hand, target, self.frozen
                )
            elif self.frozen:
                self.freezing_time = now
                overlapping, self.frozen_x, self.frozen_y, self.frozen_w, self.frozen_h, self.frozen = self.check_overlap(
                    hand, frozenBB, self.frozen
                )
                frozen_target[:4] = frozenBB

        elif hand is None:
            frozen_target = None
            # Keep frozen state and avoid stopping vibration during brief post-delay dropouts
            if self.last_hand_seen_t == 0.0 or (now - self.last_hand_seen_t > self.hand_loss_grace_s):
                self.frozen = False
                self.is_inside = False
                self.is_touched = False
                if target is None:
                    self._stop_if_active(belt_controller, now, next_state='idle')

        # 1. Grasping
        if overlapping:
            self.grasping_time = now
            self.searching = True
            if belt_controller and self.vibrate:
                self._stop_if_active(belt_controller, now, next_state='grasp', force=True)
                belt_controller.send_pulse_command(
                    channel_index=1,
                    orientation_type=BeltOrientationType.BINARY_MASK,
                    orientation=0b111100,
                    intensity=abs(depth_int),
                    on_duration_ms=150,
                    pulse_period=300,
                    pulse_iterations=5,
                    series_period=5000,
                    series_iterations=1,
                    timer_option=BeltVibrationTimerOption.RESET_TIMER,
                    exclusive_channel=False,
                    clear_other_channels=False,
                )
                self.vibrate = False
                self.prev_target = None
                frozen_target = None
            print("G R A S P !")
            return overlapping, frozen_target

        # 2. Guidance
        if hand is not None and target is not None:
            self.searching = True
            self._send_guidance(belt_controller, now, right_int, left_int, top_int, bot_int)
            return overlapping, frozen_target

        # 3. Target is located and hand can be moved into the frame
        if target is not None:
            # Wait out short hand-detection dropouts and active move-back bursts before searching
            if self.last_hand_seen_t > 0.0 and (now - self.last_hand_seen_t <= self.hand_loss_grace_s):
                return overlapping, target
            if self.state == 'move_back' and now < self.move_back_until:
                return overlapping, target

            if belt_controller and self.vibrate and (
                self.state != 'search' or now - self.last_search_cmd >= self.search_interval_s
            ):
                self.searching = False
                self.last_search_cmd = now
                if self.state != 'idle':
                    belt_controller.stop_vibration()
                belt_controller.send_pulse_command(
                    channel_index=0,
                    orientation_type=BeltOrientationType.ANGLE,
                    orientation=60,  # bottom motor
                    intensity=max(vibration_intensities['bottom'], 20),
                    on_duration_ms=150,
                    pulse_period=500,
                    pulse_iterations=5,
                    series_period=5000,
                    series_iterations=1,
                    timer_option=BeltVibrationTimerOption.RESET_TIMER,
                    exclusive_channel=False,
                    clear_other_channels=False,
                )
                self.state = 'search'
                self.last_guide_ints = None
            return overlapping, target

        # 4. Target is not in the frame yet
        else:
            self.searching = True
            self._stop_if_active(belt_controller, now, next_state='idle')
            return overlapping, None