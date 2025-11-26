// ========== ADDED FOR VLA DELTA EEF REPLAY - FILE START ==========
// This controller receives World-frame Delta EEF commands directly
// Unlike joint_impedance_ik_controller, it does NOT apply coordinate transformation
// This is designed for replaying recorded Delta EEF actions for VLA training
//
// To revert: delete this entire file
// ========== ADDED FOR VLA DELTA EEF REPLAY - FILE HEADER ==========

// Copyright (c) 2025 Franka Robotics GmbH
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <Eigen/Dense>
#include <string>

#include <controller_interface/controller_interface.hpp>
#include <franka_arm_controllers/robot_utils.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include "franka_semantic_components/franka_cartesian_pose_interface.hpp"
#include "franka_semantic_components/franka_robot_model.hpp"

#include <urdf/model.h>
#include <kdl/chain.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <kdl/chainiksolvervel_pinv.hpp>
#include <kdl/frames.hpp>
#include <kdl/jntarray.hpp>
#include <kdl_parser/kdl_parser.hpp>

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace franka_arm_controllers {

/**
 * Delta EEF IK controller to replay recorded Delta EEF actions.
 * This controller accepts World-frame Delta EEF commands (NOT velocity percentages).
 * Designed for VLA action replay.
 */
class DeltaEEFIKController : public controller_interface::ControllerInterface {
 public:
  using Vector7d = Eigen::Matrix<double, 7, 1>;
  [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration()
      const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration()
      const override;
  controller_interface::return_type update(const rclcpp::Time& time,
                                           const rclcpp::Duration& period) override;
  CallbackReturn on_init() override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;

 private:
  void update_joint_states_();
  Vector7d compute_torque_command_(const Vector7d& joint_positions_desired,
                                   const Vector7d& joint_positions_current,
                                   const Vector7d& joint_velocities_current);
  bool assign_parameters_();

  std::unique_ptr<franka_semantic_components::FrankaCartesianPoseInterface> franka_cartesian_pose_;

  Eigen::Quaterniond orientation_;
  Eigen::Vector3d position_;

  const bool k_elbow_activated_{false};

  std::string arm_id_;
  std::string namespace_prefix_;
  urdf::Model model_;
  KDL::Tree tree_;
  KDL::Chain chain_;
  unsigned int nj_;
  KDL::JntArray q_min_, q_max_, q_init_, q_result_;
  void solve_ik_(const Eigen::Vector3d& new_position, const Eigen::Quaterniond& new_orientation);
  bool is_gripper_loaded_ = true;

  std::string robot_description_;
  std::unique_ptr<franka_semantic_components::FrankaRobotModel> franka_robot_model_;

  const std::string k_robot_state_interface_name{"robot_state"};
  const std::string k_robot_model_interface_name{"robot_model"};

  Vector7d dq_filtered_;
  Vector7d k_gains_;
  Vector7d d_gains_;
  const int num_joints_{7};

  std::vector<double> joint_positions_desired_;
  std::vector<double> joint_positions_current_{0, 0, 0, 0, 0, 0, 0};
  std::vector<double> joint_velocities_current_{0, 0, 0, 0, 0, 0, 0};
  std::vector<double> joint_efforts_current_{0, 0, 0, 0, 0, 0, 0};

  // Delta EEF command subscription (World frame, NOT velocity percent)
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr delta_eef_sub_;
  void delta_eef_callback(const geometry_msgs::msg::Twist::SharedPtr msg);
  
  // ========== VLA 15Hz ACTION SUPPORT - START ==========
  // For distributing 15Hz "total delta" actions across ~67 controller update cycles
  
  // Frequency parameters
  double action_frequency_;       // 15.0 Hz (VLA inference rate)
  double controller_frequency_;   // 1000.0 Hz (Franka control loop rate)
  int steps_per_action_;          // ~67 = controller_freq / action_freq
  
  // Per-step delta (1/67th of total action)
  int remaining_steps_;                  // Counter: how many steps left for current action
  Eigen::Vector3d per_step_linear_delta_;    // Linear delta per control cycle
  Eigen::Vector3d per_step_angular_delta_;   // Angular delta per control cycle (Euler)
  Eigen::Quaterniond per_step_angular_quat_; // Rotation per control cycle (quaternion)
  
  Eigen::Vector3d target_position_;       // Target position (15Hz 명령 시 설정)
  Eigen::Quaterniond target_orientation_; // Target orientation (15Hz 명령 시 설정)
  // ========== VLA 15Hz ACTION SUPPORT - END ==========
};
}  // namespace franka_arm_controllers

// ========== ADDED FOR VLA DELTA EEF REPLAY - FILE END ==========

