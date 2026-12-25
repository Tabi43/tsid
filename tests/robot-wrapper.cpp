//
// Copyright (c) 2017 CNRS
//

#include <iostream>

#include <boost/test/unit_test.hpp>
#include <boost/utility/binary.hpp>

#include "tsid/robots/robot-wrapper.hpp"
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>

using namespace tsid;
using namespace tsid::math;
using namespace tsid::robots;

BOOST_AUTO_TEST_SUITE(BOOST_TEST_MODULE)

BOOST_AUTO_TEST_CASE(test_robot_wrapper) {
  using namespace std;
  using namespace pinocchio;

  const string romeo_model_path = TSID_SOURCE_DIR "/models/romeo";

  vector<string> package_dirs;
  package_dirs.push_back(romeo_model_path);
  string urdfFileName = package_dirs[0] + "/urdf/romeo.urdf";

  RobotWrapper robot(urdfFileName, package_dirs,
                     pinocchio::JointModelFreeFlyer(), false);

  const Model& model = robot.model();

  // Update default config bounds to take into account the Free Flyer
  Vector lb(model.lowerPositionLimit);
  lb.head<3>().fill(-10.);
  lb.segment<4>(3).fill(-1.);

  Vector ub(model.upperPositionLimit);
  ub.head<3>().fill(10.);
  ub.segment<4>(3).fill(1.);

  Vector q = pinocchio::randomConfiguration(model, lb, ub);
  Vector v = Vector::Ones(robot.nv());
  Data data(robot.model());
  robot.computeAllTerms(data, q, v);

  Vector3 com = robot.com(data);
  std::cout << com << std::endl;
  BOOST_CHECK(robot.nq() == 38);
  BOOST_CHECK(robot.nv() == 37);
}

// Leaves large values on the stack, where the next call puts its locals.
__attribute__((noinline)) void dirtyStack() {
  volatile double x[600];
  for (int i = 0; i < 600; ++i) x[i] = 1e3 + i;
}

BOOST_AUTO_TEST_CASE(test_world_oriented_frame_motions) {
  using namespace pinocchio;

  const std::string romeo_model_path = TSID_SOURCE_DIR "/models/romeo";
  RobotWrapper robot(romeo_model_path + "/urdf/romeo.urdf",
                     std::vector<std::string>(1, romeo_model_path),
                     pinocchio::JointModelFreeFlyer(), false);
  const Model& model = robot.model();
  const Model::FrameIndex frame = model.getFrameId("LWristPitch");
  Data data(model);

  for (int i = 0; i < 20; ++i) {
    const Vector ub = Vector::Ones(robot.nq());
    forwardKinematics(model, data, randomConfiguration(model, -ub, ub),
                      Vector::Random(robot.nv()), Vector::Random(robot.nv()));
    updateFramePlacements(model, data);

    dirtyStack();
    const Motion v = robot.frameVelocityWorldOriented(data, frame);
    BOOST_CHECK(v.isApprox(
        getFrameVelocity(model, data, frame, LOCAL_WORLD_ALIGNED), 1e-9));
    dirtyStack();
    const Motion a = robot.frameAccelerationWorldOriented(data, frame);
    BOOST_CHECK(a.isApprox(
        getFrameAcceleration(model, data, frame, LOCAL_WORLD_ALIGNED), 1e-9));
    dirtyStack();
    const Motion c = robot.frameClassicAccelerationWorldOriented(data, frame);
    BOOST_CHECK(c.isApprox(getFrameClassicalAcceleration(model, data, frame,
                                                         LOCAL_WORLD_ALIGNED),
                           1e-9));
  }
}

BOOST_AUTO_TEST_SUITE_END()
