// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - FILE START ==========
// Implementation of DeltaJointPositionController
// Receives 15Hz joint position deltas and distributes them over 1000Hz control loop
// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - IMPLEMENTATION ==========

// Copyright (c) 2025 Franka Robotics GmbH

#include <franka_arm_controllers/default_robot_behavior_utils.hpp>
#include <franka_arm_controllers/delta_joint_position_controller.hpp>

#include <chrono>
#include <string>

using namespace std::chrono_literals;
using Vector7d = Eigen::Matrix<double, 7, 1>;

namespace franka_arm_controllers {

controller_interface::InterfaceConfiguration
DeltaJointPositionController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration
DeltaJointPositionController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/position");
  }
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  for (int i = 1; i <= num_joints_; ++i) {
    config.names.push_back(namespace_prefix_ + arm_id_ + "_joint" + std::to_string(i) + "/effort");
  }
  for (const auto& franka_robot_model_name : franka_robot_model_->get_state_interface_names()) {
    config.names.push_back(franka_robot_model_name);
  }

  return config;
}

void DeltaJointPositionController::update_joint_states_() {
  for (auto i = 0; i < num_joints_; ++i) {
    const auto& position_interface = state_interfaces_.at(i);
    const auto& velocity_interface = state_interfaces_.at(num_joints_ + i);
    const auto& effort_interface = state_interfaces_.at(2 * num_joints_ + i);
    joint_positions_current_[i] = position_interface.get_value();
    joint_velocities_current_[i] = velocity_interface.get_value();
    joint_efforts_current_[i] = effort_interface.get_value();
  }
}

Vector7d DeltaJointPositionController::compute_torque_command_(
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

controller_interface::return_type DeltaJointPositionController::update(
    const rclcpp::Time& /*time*/,
    const rclcpp::Duration& /*period*/) {
  update_joint_states_();

  // ========== VLA 15Hz ACTION DISTRIBUTION - START ==========
  // Apply per-step delta only if we have remaining steps for current action
  Vector7d joint_positions_desired;
  
  if (remaining_steps_ > 0) {
    // Apply one step of the distributed action
    q_target_ += per_step_delta_q_;
    joint_positions_desired = q_target_;
    remaining_steps_--;
  } else {
    // No active action - hold current target position
    joint_positions_desired = q_target_;
  }
  // ========== VLA 15Hz ACTION DISTRIBUTION - END ==========

  Vector7d joint_positions_current_eigen(joint_positions_current_.data());
  Vector7d joint_velocities_current_eigen(joint_velocities_current_.data());

  auto tau_d_calculated = compute_torque_command_(
      joint_positions_desired, joint_positions_current_eigen, joint_velocities_current_eigen);

  for (int i = 0; i < num_joints_; i++) {
    command_interfaces_[i].set_value(tau_d_calculated(i));
  }

  return controller_interface::return_type::OK;
}

CallbackReturn DeltaJointPositionController::on_init() {
  return CallbackReturn::SUCCESS;
}

bool DeltaJointPositionController::assign_parameters_() {
  arm_id_ = get_node()->get_parameter("arm_id").as_string();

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

CallbackReturn DeltaJointPositionController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  if (!assign_parameters_()) {
    return CallbackReturn::FAILURE;
  }

  namespace_prefix_ = get_node()->get_namespace();

  if (namespace_prefix_ == "/" || namespace_prefix_.empty()) {
    namespace_prefix_.clear();
  } else {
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

  // ========== SUBSCRIBE TO DELTA JOINT COMMANDS - START ==========
  delta_joint_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
      "delta_joint_position_controller/commanded_delta_joint", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) { 
        this->delta_joint_callback(msg); 
      });

  RCLCPP_INFO(get_node()->get_logger(),
              "Subscribed to delta_joint_position_controller/commanded_delta_joint (7D joint deltas)");
  // ========== SUBSCRIBE TO DELTA JOINT COMMANDS - END ==========

  // ========== VLA 15Hz ACTION SUPPORT - INITIALIZATION - START ==========
  action_frequency_ = 15.0;
  controller_frequency_ = 1000.0;
  steps_per_action_ = static_cast<int>(std::round(controller_frequency_ / action_frequency_));
  
  remaining_steps_ = 0;
  per_step_delta_q_.setZero();
  q_target_.setZero();
  
  RCLCPP_INFO(get_node()->get_logger(),
              "VLA 15Hz action support: action_freq=%.1f Hz, controller_freq=%.1f Hz, steps_per_action=%d",
              action_frequency_, controller_frequency_, steps_per_action_);
  // ========== VLA 15Hz ACTION SUPPORT - INITIALIZATION - END ==========

  return CallbackReturn::SUCCESS;
}

CallbackReturn DeltaJointPositionController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  dq_filtered_.setZero();
  joint_positions_current_.resize(num_joints_);
  joint_velocities_current_.resize(num_joints_);
  joint_efforts_current_.resize(num_joints_);

  franka_robot_model_->assign_loaned_state_interfaces(state_interfaces_);

  // Initialize q_target to current position
  update_joint_states_();
  for (int i = 0; i < num_joints_; ++i) {
    q_target_(i) = joint_positions_current_[i];
  }
  
  RCLCPP_INFO(get_node()->get_logger(), "Controller activated. Initial position set.");

  return CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn DeltaJointPositionController::on_deactivate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  return CallbackReturn::SUCCESS;
}

// ========== VLA 15Hz ACTION CALLBACK - START ==========
void DeltaJointPositionController::delta_joint_callback(
    const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
  
  if (msg->data.size() != static_cast<size_t>(num_joints_)) {
    RCLCPP_ERROR(get_node()->get_logger(), 
                 "Received delta_q with incorrect size: %ld (expected %d)",
                 msg->data.size(), num_joints_);
    return;
  }
  
  // Extract TOTAL delta for this 1/15s action window
  Vector7d total_delta_q;
  for (int i = 0; i < num_joints_; ++i) {
    total_delta_q(i) = msg->data[i];
  }
  
  // Compute per-step delta by dividing total by steps_per_action (~67)
  per_step_delta_q_ = total_delta_q / static_cast<double>(steps_per_action_);
  
  // Reset step counter - this is a NEW action
  remaining_steps_ = steps_per_action_;
  
  // Note: We do NOT move the robot here!
  // Movement happens in update() which runs at 1000Hz
}
// ========== VLA 15Hz ACTION CALLBACK - END ==========

}  // namespace franka_arm_controllers

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(franka_arm_controllers::DeltaJointPositionController,
                       controller_interface::ControllerInterface)

// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - FILE END ==========

