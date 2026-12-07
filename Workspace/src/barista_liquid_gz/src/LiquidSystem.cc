// Gazebo side of the liquid simulation (barista_control/nodes/liquid_sim.py does
// the physics). Two jobs only:
//
//   /liquid/wrench  gz.msgs.EntityWrench  entity.name "model::link" (or "model" for
//       its canonical link); force/torque in world frame about the link origin
//       (plus force_offset in link frame, which the ROS bridge leaves at zero).
//       The latest message per entity REPLACES the previous one and is applied
//       every step (ApplyLinkWrench appends persistent wrenches instead).
//   /liquid/visual  gz.msgs.Float_V  k x [x y z qw qx qy qz sx sy sz] world-frame
//       cylinders, drawn as GUI-only markers (invisible to sensors); a zero
//       scale removes one.
//   <scale_topic> (optional SDF)  gz.msgs.Wrench of a load cell; its reading in
//       grams (force.z / <gravity> - <tare>) is drawn as text at <label_pos>.
//
// Load it from any model or world:
//   <plugin filename="BaristaLiquidSystem" name="barista_liquid_gz::LiquidSystem"/>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <string>

#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/entity_wrench.pb.h>
#include <gz/msgs/float_v.pb.h>
#include <gz/msgs/marker_v.pb.h>
#include <gz/msgs/wrench.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/transport/Node.hh>

namespace barista_liquid_gz
{
using namespace gz;

class LiquidSystem : public sim::System,
                     public sim::ISystemConfigure,
                     public sim::ISystemPreUpdate
{
public:
  void Configure(const sim::Entity &, const std::shared_ptr<const sdf::Element> &sdf,
                 sim::EntityComponentManager &, sim::EventManager &) override
  {
    node.Subscribe("/liquid/wrench", &LiquidSystem::OnWrench, this);
    node.Subscribe("/liquid/visual", &LiquidSystem::OnVisual, this);
    if (!sdf->HasElement("scale_topic")) return;
    gravity = sdf->Get<double>("gravity", 9.8).first;
    tare = sdf->Get<double>("tare", 0.0).first;
    label = sdf->Get<math::Vector3d>("label_pos", label).first;
    node.Subscribe(sdf->Get<std::string>("scale_topic"), &LiquidSystem::OnScale, this);
  }

  void PreUpdate(const sim::UpdateInfo &info, sim::EntityComponentManager &ecm) override
  {
    if (info.paused) return;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto &[name, w] : wrenches)
    {
      sim::Link link(Resolve(name, ecm));
      if (link.Valid(ecm))
        link.AddWorldWrench(ecm, msgs::Convert(w.force()), msgs::Convert(w.torque()),
                            msgs::Convert(w.force_offset()));
    }
  }

private:
  sim::Entity Resolve(const std::string &name, const sim::EntityComponentManager &ecm)
  {
    auto &e = links[name];
    if (e != sim::kNullEntity) return e;
    auto found = sim::entitiesFromScopedName(name, ecm);
    if (found.empty()) return sim::kNullEntity;
    sim::Model model(*found.begin());
    return e = model.Valid(ecm) ? model.CanonicalLink(ecm) : *found.begin();
  }

  void OnWrench(const msgs::EntityWrench &msg)
  {
    std::lock_guard<std::mutex> lock(mutex);
    wrenches[msg.entity().name()] = msg.wrench();
  }

  // load-cell reading as text, low-passed and drawn at 10 Hz (sensor runs at 100 Hz)
  void OnScale(const msgs::Wrench &msg)
  {
    grams += 0.1 * ((msg.force().z() / gravity - tare) * 1000.0 - grams);
    if (++scale_count % 10) return;
    msgs::Marker m;
    m.set_ns("scale");
    m.set_id(1);
    m.set_action(msgs::Marker::ADD_MODIFY);
    m.set_type(msgs::Marker::TEXT);
    m.set_visibility(msgs::Marker::GUI);
    m.set_text(std::to_string(static_cast<int>(std::lround(grams))) + " g");
    msgs::Set(m.mutable_pose(), math::Pose3d(label, math::Quaterniond::Identity));
    msgs::Set(m.mutable_scale(), math::Vector3d(0.06, 0.06, 0.06));
    const math::Color white(1.f, 1.f, 1.f, 1.f);
    msgs::Set(m.mutable_material()->mutable_ambient(), white);
    msgs::Set(m.mutable_material()->mutable_diffuse(), white);
    std::function<void(const msgs::Boolean &, const bool)> ignore = [](auto &, bool) {};
    node.Request("/marker", m, ignore);
  }

  void OnVisual(const msgs::Float_V &msg)
  {
    msgs::Marker_V markers;
    for (int i = 0; i + 10 <= msg.data_size(); i += 10)
    {
      const int id = i / 10 + 1;      // marker id 0 means "new marker" to the GUI
      const bool show = msg.data(i + 7) > 0.f;
      if (!show && !shown.count(id)) continue;      // already hidden
      auto *m = markers.add_marker();
      m->set_ns("liquid");
      m->set_id(id);
      if (!show)
      {
        m->set_action(msgs::Marker::DELETE_MARKER);
        shown.erase(id);
        continue;
      }
      shown.insert(id);
      m->set_action(msgs::Marker::ADD_MODIFY);
      m->set_type(msgs::Marker::CYLINDER);
      m->set_visibility(msgs::Marker::GUI);
      msgs::Set(m->mutable_pose(), math::Pose3d(
        msg.data(i), msg.data(i + 1), msg.data(i + 2),
        msg.data(i + 3), msg.data(i + 4), msg.data(i + 5), msg.data(i + 6)));
      msgs::Set(m->mutable_scale(), math::Vector3d(msg.data(i + 7), msg.data(i + 8), msg.data(i + 9)));
      const math::Color blue(0.25f, 0.5f, 0.95f, 0.8f);
      msgs::Set(m->mutable_material()->mutable_ambient(), blue);
      msgs::Set(m->mutable_material()->mutable_diffuse(), blue);
    }
    if (markers.marker_size() == 0) return;
    std::function<void(const msgs::Boolean &, const bool)> ignore = [](auto &, bool) {};
    node.Request("/marker_array", markers, ignore);
  }

  transport::Node node;
  std::mutex mutex;
  std::map<std::string, msgs::Wrench> wrenches;
  std::map<std::string, sim::Entity> links;
  std::set<int> shown;      // marker ids currently drawn (visual callback thread only)
  double gravity{9.8}, tare{0.0}, grams{0.0};
  math::Vector3d label{0, 0, 1};
  unsigned scale_count{0};
};
}  // namespace barista_liquid_gz

GZ_ADD_PLUGIN(barista_liquid_gz::LiquidSystem, gz::sim::System,
              gz::sim::ISystemConfigure, gz::sim::ISystemPreUpdate)
