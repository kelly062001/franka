// ========== ADDED FOR VLA DELTA EEF REPLAY - FILE START ==========
// This controller implementation receives World-frame Delta EEF directly
// Key difference from joint_impedance_ik_controller:
//   - NO coordinate transformation (already in World frame)
//   - Subscribes to delta_eef commands instead of velocity percent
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

#include <franka_arm_controllers/default_robot_behavior_utils.hpp>
#include <franka_arm_controllers/delta_eef_ik_controller.hpp>

#include <chrono>
#include <string>

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

using namespace std::chrono_literals;
using Vector7d = Eigen::Matrix<double, 7, 1>;

namespace franka_arm_controllers {

controller_interface::InterfaceConfiguration
DeltaEEFIKController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration
DeltaEEFIKController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  config.names = franka_cartesian_pose_->get_state_interface_names();
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) +
                           "/position");
  }
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) +
                           "/velocity");
  }
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/effort");
  }
  for (const auto& franka_robot_model_name : franka_robot_model_->get_state_interface_names()) {
    config.names.push_back(franka_robot_model_name);
  }

  return config;
}

void DeltaEEFIKController::update_joint_states_() {
  for (auto i = 0; i < num_joints_; ++i) {
    const auto& position_interface = state_interfaces_.at(16 + i);
    const auto& velocity_interface = state_interfaces_.at(23 + i);
    const auto& effort_interface = state_interfaces_.at(30 + i);
    joint_positions_current_[i] = position_interface.get_value();
    q_init_(i) = joint_positions_current_[i];
    joint_velocities_current_[i] = velocity_interface.get_value();
    joint_efforts_current_[i] = effort_interface.get_value();
  }
}

Vector7d DeltaEEFIKController::compute_torque_command_(
    const Vector7d& joint_positions_desired,
    const Vector7d& joint_positions_current,
    const Vector7d& joint_velocities_current) {
  std::array<double, 7> coriolis_array = franka_robot_model_->getCoriolisForceVector();
  Vector7d coriolis(coriolis_array.data());
  const double kAlpha = 0.99;
  dq_filtered_ = (1 - kAlpha) * dq_filtered_ + kAlpha * joint_velocities_current;
  Vector7d q_error = joint_positions_desired - joint_positions_current;
  Vector7d tau_d_calculated =
      k_gains_.cwiseProduct(q_error) - d_gains_.cwiseProduct(dq_filtered_) + coriolis;

  return tau_d_calculated;
}

controller_interface::return_type DeltaEEFIKController::update(
    const rclcpp::Time& /*time*/,
    const rclcpp::Duration& /*period*/) {
  update_joint_states_();
  std::tie(orientation_, position_) = franka_cartesian_pose_->getCurrentOrientationAndTranslation();

  // ========== VLA 15Hz ACTION DISTRIBUTION - START ==========
  // Apply per-step delta only if we have remaining steps for current action
  Eigen::Vector3d new_position;
  Eigen::Quaterniond new_orientation;
  
  if (remaining_steps_ > 0) {
    // Apply one step of the distributed action
    new_position = position_ + per_step_linear_delta_;
    new_orientation = orientation_ * per_step_angular_quat_;
    remaining_steps_--;
  } else {
    // No active action - hold current position (zero delta)
    new_position = position_;
    new_orientation = orientation_;
  }
  // ========== VLA 15Hz ACTION DISTRIBUTION - END ==========

  solve_ik_(new_position, new_orientation);

  if (joint_positions_desired_.empty()) {
    return controller_interface::return_type::OK;
  }

  Vector7d joint_positions_desired_eigen(joint_positions_desired_.data());
  Vector7d joint_positions_current_eigen(joint_positions_current_.data());
  Vector7d joint_velocities_current_eigen(joint_velocities_current_.data());

  auto tau_d_calculated = compute_torque_command_(
      joint_positions_desired_eigen, joint_positions_current_eigen, joint_velocities_current_eigen);

  for (int i = 0; i < num_joints_; i++) {
    command_interfaces_[i].set_value(tau_d_calculated(i));
  }

  return controller_interface::return_type::OK;
}

CallbackReturn DeltaEEFIKController::on_init() {
  franka_cartesian_pose_ =
      std::make_unique<franka_semantic_components::FrankaCartesianPoseInterface>(
          franka_semantic_components::FrankaCartesianPoseInterface(k_elbow_activated_));

  return CallbackReturn::SUCCESS;
}

bool DeltaEEFIKController::assign_parameters_() {
  arm_id_ = get_node()->get_parameter("arm_id").as_string();
  is_gripper_loaded_ = get_node()->get_parameter("load_gripper").as_string() == "true";

  auto k_gains = get_node()->get_parameter("k_gains").as_double_array();
  auto d_gains = get_node()->get_parameter("d_gains").as_double_array();
  if (k_gains.empty()) {
    RCLCPP_FATAL(get_node()->get_logger(), "k_gains parameter not set");
    return false;
  }
  if (k_gains.size() != static_cast<uint>(num_joints_)) {
    RCLCPP_FATAL(get_node()->get_logger(), "k_gains should be of size %d but is of size %ld",
                 num_joints_, k_gains.size());
    return false;
  }
  if (d_gains.empty()) {
    RCLCPP_FATAL(get_node()->get_logger(), "d_gains parameter not set");
    return false;
  }
  if (d_gains.size() != static_cast<uint>(num_joints_)) {
    RCLCPP_FATAL(get_node()->get_logger(), "d_gains should be of size %d but is of size %ld",
                 num_joints_, d_gains.size());
    return false;
  }
  for (int i = 0; i < num_joints_; ++i) {
    d_gains_(i) = d_gains.at(i);
    k_gains_(i) = k_gains.at(i);
  }
  return true;
}

CallbackReturn DeltaEEFIKController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  if (!assign_parameters_()) {
    return CallbackReturn::FAILURE;
  }

  namespace_prefix_ = get_node()->get_namespace();

  if (namespace_prefix_ == "/" || namespace_prefix_.empty()) {
    namespace_prefix_.clear();
  } else {
    // Remove leading slash and add trailing underscore
    namespace_prefix_ = namespace_prefix_.substr(1) + "_";
  }

  franka_robot_model_ = std::make_unique<franka_semantic_components::FrankaRobotModel>(
      franka_semantic_components::FrankaRobotModel(arm_id_ + "/" + k_robot_model_interface_name,
                                                   arm_id_ + "/" + k_robot_state_interface_name));

  auto collision_client = get_node()->create_client<franka_msgs::srv::SetFullCollisionBehavior>(
      "service_server/set_full_collision_behavior");

  auto request = DefaultRobotBehavior::getDefaultCollisionBehaviorRequest();
  auto future_result = collision_client->async_send_request(request);

  auto success = future_result.get();

  if (!success->success) {
    RCLCPP_FATAL(get_node()->get_logger(), "Failed to set default collision behavior.");
    return CallbackReturn::ERROR;
  } else {
    RCLCPP_INFO(get_node()->get_logger(), "Default collision behavior set.");
  }

  auto parameters_client =
      std::make_shared<rclcpp::AsyncParametersClient>(get_node(), "robot_state_publisher");
  parameters_client->wait_for_service();

  auto future = parameters_client->get_parameters({"robot_description"});
  auto result = future.get();
  if (!result.empty()) {
    robot_description_ = result[0].value_to_string();
  } else {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to get robot_description parameter.");
  }

  arm_id_ = robot_utils::getRobotNameFromDescription(robot_description_, get_node()->get_logger());

  // ========== KEY DIFFERENCE FROM joint_impedance_ik_controller - START ==========
  // Subscribe to Delta EEF commands (World frame, in meters/radians)
  // NOT velocity percentages - these are absolute delta values
  delta_eef_sub_ = get_node()->create_subscription<geometry_msgs::msg::Twist>(
      "delta_eef_controller/commanded_delta_eef", 10,
      [this](const geometry_msgs::msg::Twist::SharedPtr msg) { this->delta_eef_callback(msg); });

  RCLCPP_INFO(get_node()->get_logger(),
              "Subscribed to delta_eef_controller/commanded_delta_eef (World frame Delta EEF)");
  // ========== KEY DIFFERENCE FROM joint_impedance_ik_controller - END ==========

  // ========== VLA 15Hz ACTION SUPPORT - INITIALIZATION - START ==========
  // Initialize frequency parameters for distributing 15Hz actions across controller cycles
  action_frequency_ = 15.0;         // VLA inference rate (Hz)
  controller_frequency_ = 1000.0;   // Franka control loop rate (Hz)
  steps_per_action_ = static_cast<int>(std::round(controller_frequency_ / action_frequency_));
  
  remaining_steps_ = 0;
  per_step_linear_delta_.setZero();
  per_step_angular_delta_.setZero();
  per_step_angular_quat_.setIdentity();
  
  RCLCPP_INFO(get_node()->get_logger(),
              "VLA 15Hz action support: action_freq=%.1f Hz, controller_freq=%.1f Hz, steps_per_action=%d",
              action_frequency_, controller_frequency_, steps_per_action_);
  // ========== VLA 15Hz ACTION SUPPORT - INITIALIZATION - END ==========

  if (!model_.initString(robot_description_)) {
    RCLCPP_FATAL(get_node()->get_logger(), "Failed to parse processed URDF");
    return CallbackReturn::FAILURE;
  }

  if (!kdl_parser::treeFromUrdfModel(model_, tree_)) {
    RCLCPP_FATAL(get_node()->get_logger(), "Failed to convert URDF to KDL tree.");
    return CallbackReturn::FAILURE;
  }

  std::string tcp_name = namespace_prefix_ + "fr3_hand_tcp";
  if (!tree_.getChain("base", tcp_name, chain_)) {
    RCLCPP_FATAL(get_node()->get_logger(), "Failed to extract KDL chain.");
    return CallbackReturn::FAILURE;
  }

  nj_ = chain_.getNrOfJoints();
  q_min_ = KDL::JntArray(nj_);
  q_max_ = KDL::JntArray(nj_);
  q_init_ = KDL::JntArray(nj_);
  q_result_ = KDL::JntArray(nj_);

  // Extract joint limits from URDF
  unsigned int j = 0;
  for (const auto& segment : chain_.segments) {
    const KDL::Joint& kdl_joint = segment.getJoint();
    if (kdl_joint.getType() == KDL::Joint::None) {
      continue;
    }

    const std::string& joint_name = kdl_joint.getName();
    auto joint = model_.getJoint(joint_name);
    if (!joint || !joint->limits) {
      RCLCPP_FATAL(get_node()->get_logger(), "No limits found for joint: %s", joint_name.c_str());
      return CallbackReturn::FAILURE;
    }

    q_min_(j) = joint->limits->lower;
    q_max_(j) = joint->limits->upper;
    q_init_(j) = (q_max_(j) + q_min_(j)) / 2;
    ++j;
  }

  return CallbackReturn::SUCCESS;
}

CallbackReturn DeltaEEFIKController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  dq_filtered_.setZero();
  joint_positions_desired_.reserve(num_joints_);
  joint_positions_current_.reserve(num_joints_);
  joint_velocities_current_.reserve(num_joints_);
  joint_efforts_current_.reserve(num_joints_);

  franka_cartesian_pose_->assign_loaned_state_interfaces(state_interfaces_);
  franka_robot_model_->assign_loaned_state_interfaces(state_interfaces_);

  return CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn DeltaEEFIKController::on_deactivate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  franka_cartesian_pose_->release_interfaces();
  return CallbackReturn::SUCCESS;
}

// ========== VLA 15Hz ACTION CALLBACK - START ==========
// This callback receives 15Hz "TOTAL delta" actions (not per-step deltas!)
// Each action represents the intended EEF movement over the next 1/15 second
// We distribute this total delta across ~67 controller update cycles
void DeltaEEFIKController::delta_eef_callback(
    const geometry_msgs::msg::Twist::SharedPtr msg) {
  
  // Extract TOTAL delta for this 1/15s action window
  Eigen::Vector3d total_linear_delta(
      msg->linear.x,
      msg->linear.y,
      msg->linear.z
  );
  
  Eigen::Vector3d total_angular_delta(
      msg->angular.x,
      msg->angular.y,
      msg->angular.z
  );
  
  // Compute per-step deltas by dividing total by steps_per_action (~67)
  per_step_linear_delta_ = total_linear_delta / static_cast<double>(steps_per_action_);
  per_step_angular_delta_ = total_angular_delta / static_cast<double>(steps_per_action_);
  
  // Convert per-step angular delta (Euler) to per-step quaternion
  Eigen::AngleAxisd rollAngle(per_step_angular_delta_.x(), Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd pitchAngle(per_step_angular_delta_.y(), Eigen::Vector3d::UnitY());
  Eigen::AngleAxisd yawAngle(per_step_angular_delta_.z(), Eigen::Vector3d::UnitZ());
  per_step_angular_quat_ = yawAngle * pitchAngle * rollAngle;
  
  // Reset step counter - this is a NEW action
  remaining_steps_ = steps_per_action_;
  
  // Note: We do NOT move the robot here!
  // Movement happens in update() which runs at 1000Hz
}
// ========== VLA 15Hz ACTION CALLBACK - END ==========

void DeltaEEFIKController::solve_ik_(const Eigen::Vector3d& new_position,
                                           const Eigen::Quaterniond& new_orientation) {
  KDL::ChainFkSolverPos_recursive fk_solver(chain_);
  KDL::ChainIkSolverVel_pinv vel_solver(chain_);
  KDL::ChainIkSolverPos_NR_JL ik_solver(chain_, q_min_, q_max_, fk_solver, vel_solver, 100, 1e-6);

  KDL::Rotation kdl_rot = KDL::Rotation::Quaternion(new_orientation.x(), new_orientation.y(),
                                                    new_orientation.z(), new_orientation.w());
  KDL::Vector kdl_pos(new_position.x(), new_position.y(), new_position.z());
  KDL::Frame desired_pose(kdl_rot, kdl_pos);

  int status = ik_solver.CartToJnt(q_init_, desired_pose, q_result_);
  if (status < 0) {
    RCLCPP_FATAL(get_node()->get_logger(), "IK Failed with error code: %d", status);
    throw std::runtime_error("IK Failed");
  }

  std::vector<double> joint_vector(q_result_.data.data(), q_result_.data.data() + q_result_.rows());

  joint_positions_desired_ = joint_vector;
}

}  // namespace franka_arm_controllers

#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(franka_arm_controllers::DeltaEEFIKController,
                       controller_interface::ControllerInterface)

// ========== ADDED FOR VLA DELTA EEF REPLAY - FILE END ==========

