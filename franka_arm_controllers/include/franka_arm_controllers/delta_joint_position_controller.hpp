// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - FILE START ==========
// Header for DeltaJointPositionController
// Receives 15Hz joint position deltas and distributes them over 1000Hz control loop
// Similar to DeltaEEFIKController but for joint space
// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - HEADER ==========

// Copyright (c) 2025 Franka Robotics GmbH

#ifndef FRANKA_ARM_CONTROLLERS__DELTA_JOINT_POSITION_CONTROLLER_HPP_
#define FRANKA_ARM_CONTROLLERS__DELTA_JOINT_POSITION_CONTROLLER_HPP_

#include <Eigen/Dense>
#include <controller_interface/controller_interface.hpp>
#include <franka_semantic_components/franka_robot_model.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace franka_arm_controllers {

class DeltaJointPositionController : public controller_interface::ControllerInterface {
 public:
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(const rclcpp::Time& time,
                                          const rclcpp::Duration& period) override;
  CallbackReturn on_init() override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;

 private:
  using Vector7d = Eigen::Matrix<double, 7, 1>;

  // Parameters
  const int num_joints_ = 7;
  std::string arm_id_;
  std::string namespace_prefix_;
  Vector7d k_gains_;
  Vector7d d_gains_;

  // State
  std::unique_ptr<franka_semantic_components::FrankaRobotModel> franka_robot_model_;
  std::vector<double> joint_positions_current_;
  std::vector<double> joint_velocities_current_;
  std::vector<double> joint_efforts_current_;
  Vector7d dq_filtered_;

  // VLA 15Hz action distribution
  double action_frequency_;
  double controller_frequency_;
  int steps_per_action_;
  int remaining_steps_;
  Vector7d per_step_delta_q_;
  Vector7d q_target_;

  // Subscriber
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr delta_joint_sub_;

  // Methods
  void update_joint_states_();
  Vector7d compute_torque_command_(const Vector7d& joint_positions_desired,
                                   const Vector7d& joint_positions_current,
                                   const Vector7d& joint_velocities_current);
  void delta_joint_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
  bool assign_parameters_();

  // State interface names
  inline static const std::string k_robot_model_interface_name{"robot_model"};
  inline static const std::string k_robot_state_interface_name{"robot_state"};
};

}  // namespace franka_arm_controllers

#endif  // FRANKA_ARM_CONTROLLERS__DELTA_JOINT_POSITION_CONTROLLER_HPP_

// ========== ADDED FOR VLA JOINT VELOCITY REPLAY - FILE END ==========





