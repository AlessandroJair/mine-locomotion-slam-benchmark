#include <control_toolbox/pid.h>
#include <controller_interface/controller.h>
#include <hardware_interface/joint_command_interface.h>
#include <pluginlib/class_list_macros.h>
#include <realtime_tools/realtime_buffer.h>
#include <std_msgs/Float64.h>

namespace side_drive_controller
{
class SideVelocityController
  : public controller_interface::Controller<hardware_interface::EffortJointInterface>
{
public:
  bool init(hardware_interface::EffortJointInterface* hw, ros::NodeHandle& n) override
  {
    std::vector<std::string> names;
    if (!n.getParam("joints", names) || names.empty())
    {
      ROS_ERROR("%s: ~joints must be a non-empty list", n.getNamespace().c_str());
      return false;
    }
    for (const auto& j : names)
      joints_.push_back(hw->getHandle(j));
    if (!pid_.init(ros::NodeHandle(n, "pid")))
      return false;
    command_.writeFromNonRT(0.0);
    sub_ = n.subscribe("command", 1, &SideVelocityController::commandCb, this);
    return true;
  }

  void starting(const ros::Time&) override
  {
    command_.writeFromNonRT(0.0);
    pid_.reset();
  }

  void update(const ros::Time&, const ros::Duration& period) override
  {
    double v = 0.0;
    for (auto& j : joints_)
      v += j.getVelocity();
    v /= joints_.size();
    const double effort = pid_.computeCommand(*command_.readFromRT() - v, period);
    for (auto& j : joints_)
      j.setCommand(effort);
  }

private:
  void commandCb(const std_msgs::Float64ConstPtr& msg)
  {
    command_.writeFromNonRT(msg->data);
  }

  std::vector<hardware_interface::JointHandle> joints_;
  control_toolbox::Pid pid_;
  realtime_tools::RealtimeBuffer<double> command_;
  ros::Subscriber sub_;
};
}  // namespace side_drive_controller

PLUGINLIB_EXPORT_CLASS(side_drive_controller::SideVelocityController, controller_interface::ControllerBase)
