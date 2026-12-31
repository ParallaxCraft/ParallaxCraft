//! The colour fringes of the photos (`parallaxcraft_image::fringe`, pxc-nwxq): the lateral
//! chromatic aberration of each sensor, estimated from its own photos, which the window tasks take
//! out of the pixels that they sample.
//!
//! In the first round, beside the plan, a measuring task per [`WINDOW_PHOTOS`] photos of an even
//! sample of [`SAMPLE`] photos of each sensor (`c10.fringe`) decodes them and gives what they say
//! about its shifts; the evidence adds up, so one fit task after them (`c10.fringe_fit`) gives the
//! shifts of every sensor, or none for a sensor whose photos show none. The photos of such a sensor
//! are read as they are.
//!
//! The estimate is not a setting: it decides from the photos, and a photo without the aberration
//! keeps its bytes. The other readers of this stage take the photos uncorrected: the focus and the
//! sharpness work on luma, which is what the shifts are against, and the ghosting filter on the box
//! means of the footprints of its cells.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_image::fringe::{Evidence, FRINGE_VERSION, Fringe, fit, measure};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ContentHash, ExcludedImages, ImageId, SensorId};
use serde::{Deserialize, Serialize};

use super::{
    DECODE_LIMITS, Inventory, MAX_PHOTO_BYTES, MEMORY_BASE, OrientedComponent, PARAM_MEMORY, PARAM_WINDOW,
    PARAM_WINDOW_PHOTOS, PHOTO_PER_PIXEL, WINDOW_PHOTOS, declared_memory, index_param, read_component,
    read_inventory, window_photos, wrong_input,
};
use crate::photo::PhotoError;
use crate::stage::{Names, PlannedTask, get_json, put_json};
use crate::stages::c01_ingest::ImageRecord;
use crate::stages::method_values;
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

const MEASURE_KIND: &str = "c10.fringe";
const FIT_KIND: &str = "c10.fringe_fit";
/// The name of the fit task, whose output the window tasks read after the plan.
pub(super) const FIT_TASK: &str = "fringe";
/// The photos measured of each sensor, evenly spaced. On the camera that the estimate was made on,
/// four samples of 6 photos agree within 7 % at the frame corner.
const SAMPLE: usize = 24;

#[derive(Debug)]
pub(super) struct MeasureTask;
#[derive(Debug)]
pub(super) struct FitTask;
pub(super) static MEASURE: MeasureTask = MeasureTask;
pub(super) static FIT: FitTask = FitTask;

/// The output of a measuring task: the evidence of its photos, added up per sensor.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measured {
    sensors: BTreeMap<SensorId, Seen>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Seen {
    photos: u32,
    evidence: Evidence,
}

/// The output of the fit task.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Fringes {
    /// Every sensor of the component's images.
    sensors: BTreeMap<SensorId, SensorFringe>,
    /// The images of the sensors with a shift, with their sensor, by image id.
    images: Vec<(ImageId, SensorId)>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SensorFringe {
    label: String,
    /// The photos measured, and the size of the first.
    photos: u32,
    size: (u32, u32),
    /// `None`: the photos show no shift.
    fringe: Option<Fringe>,
}

impl Fringes {
    /// Adds a sensor and its images.
    fn add(&mut self, sensor: SensorId, seen: SensorFringe, images: impl Iterator<Item = ImageId>) {
        if seen.fringe.is_some() {
            self.images.extend(images.map(|i| (i, sensor)));
            self.images.sort();
        }
        self.sensors.insert(sensor, seen);
    }

    pub(super) fn read(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Self, TaskFailure> {
        get_json(store, name, FIT_KIND)
    }

    /// The shifts to take out of the photo of `image`; `None`: read it as it is.
    pub(super) fn of(&self, image: u64) -> Option<&Fringe> {
        let at = self.images.binary_search_by_key(&ImageId(image), |(i, _)| *i).ok()?;
        self.sensors.get(&self.images[at].1)?.fringe.as_ref()
    }

    /// For the stage's report, a line per sensor whose fringes were taken out: the shifts of red and
    /// blue against the luma at the frame corner, in its photos' pixels.
    pub(super) fn corrected(&self) -> Vec<String> {
        self.sensors
            .values()
            .filter_map(|s| {
                let [red, blue] = s.fringe.as_ref()?.at_corner(s.size);
                Some(format!("{}: red {red:+.1} px, blue {blue:+.1} px at the frame corner", s.label))
            })
            .collect()
    }
}

/// The used images of the component, by sensor, each in the order of their ids.
fn by_sensor<'a>(
    inventory: &'a Inventory,
    excluded: &ExcludedImages,
    component: &OrientedComponent,
) -> BTreeMap<SensorId, Vec<&'a ImageRecord>> {
    let used: BTreeSet<ImageId> = component.images.iter().copied().collect();
    let mut out: BTreeMap<SensorId, Vec<&ImageRecord>> = BTreeMap::new();
    for r in &inventory.images {
        if used.contains(&r.id) && r.eligible && !excluded.contains(&r.label) {
            out.entry(r.sensor).or_default().push(r);
        }
    }
    out.values_mut().for_each(|v| v.sort_by_key(|r| r.id));
    out
}

/// The photos that are measured: [`SAMPLE`] of each sensor, evenly spaced (all when it has fewer).
fn sample<'a>(sensors: &BTreeMap<SensorId, Vec<&'a ImageRecord>>) -> Vec<&'a ImageRecord> {
    sensors
        .values()
        .flat_map(|photos| {
            let n = photos.len().min(SAMPLE);
            (0..n).map(move |i| photos[i * photos.len() / n])
        })
        .collect()
}

/// The measuring tasks and the fit of the first round, with the exclusion (`shared`) and the pixels
/// of the largest photo.
pub(super) fn plan_tasks(
    (inventory, component): (&Inventory, &OrientedComponent),
    excluded: &ExcludedImages,
    inputs: [ContentHash; 2],
    shared: &BTreeMap<String, String>,
    photo_pixels: u64,
) -> Vec<PlannedTask> {
    let task = |name: String, kind: &'static dyn TaskKind, after: Vec<String>, more: Vec<(&str, String)>| {
        let mut params = shared.clone();
        params.extend(more.into_iter().map(|(k, v)| (k.to_string(), v)));
        PlannedTask {
            name,
            kind,
            items: vec![],
            item_specs: vec![],
            inputs: inputs.to_vec(),
            after,
            after_items: vec![],
            params,
        }
    };
    let photos = sample(&by_sensor(inventory, excluded, component)).len();
    let memory = MEMORY_BASE + photo_pixels * PHOTO_PER_PIXEL;
    let mut tasks: Vec<PlannedTask> = (0..photos.div_ceil(WINDOW_PHOTOS as usize))
        .map(|w| {
            let more = vec![
                (PARAM_WINDOW_PHOTOS, WINDOW_PHOTOS.to_string()),
                (PARAM_WINDOW, w.to_string()),
                (PARAM_MEMORY, memory.to_string()),
            ];
            task(format!("fringe-{w}"), &MEASURE, vec![], more)
        })
        .collect();
    let measured = tasks.iter().map(|t| t.name.clone()).collect();
    tasks.push(task(FIT_TASK.into(), &FIT, measured, vec![(PARAM_MEMORY, MEMORY_BASE.to_string())]));
    tasks
}

/// Not C10's format: the estimate changes only with its own method, so that a new version of the
/// raster does not measure the photos again.
fn info(id: &'static str) -> KindInfo {
    KindInfo { id, version: FRINGE_VERSION, required: true, input_errors: &["wrong_input"], variants: 1 }
}

/// The values of the estimate and the correction, for the keys of the tasks that use them.
pub(super) fn values() -> BTreeMap<String, String> {
    method_values(&[("fringe", &(FRINGE_VERSION, SAMPLE))])
}

/// The image list and the component that both kinds read first, and the exclusion.
fn inputs(
    input: &TaskInput,
    env: &dyn TaskEnv,
) -> Result<(Inventory, OrientedComponent, ExcludedImages), TaskFailure> {
    let [inventory, component, ..] = input.inputs.as_slice() else {
        return Err(wrong_input("a fringe task reads the image list and the component"));
    };
    let excluded = ExcludedImages::of_settings(&input.params).map_err(wrong_input)?;
    Ok((read_inventory(env.store(), inventory)?, read_component(env.store(), component)?, excluded))
}

impl TaskKind for MeasureTask {
    fn info(&self) -> KindInfo {
        info(MEASURE_KIND)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let window = index_param(&input.params, PARAM_WINDOW)? as usize;
        let per = window_photos(&input.params)? as usize;
        let (inventory, component, excluded) = inputs(input, env)?;
        let photos = sample(&by_sensor(&inventory, &excluded, &component));
        let mut out = Measured::default();
        for r in photos.iter().skip(window * per).take(per) {
            env.check_cancel()?;
            let size = (r.content.width, r.content.height);
            let at = crate::photo::locate(env, input, r.content.hash)?;
            let pinned = at.pinned(r.content.hash, MAX_PHOTO_BYTES);
            let whole = parallaxcraft_image::Part { x0: 0, y0: 0, x1: size.0, y1: size.1 };
            let image = crate::photo::decoded_part(env, &pinned, &DECODE_LIMITS, size, whole)
                .map_err(|e| match e {
                    PhotoError::Failure(f) => f,
                    PhotoError::Decode(e) => wrong_input(format!("{}/{}: {e}", at.root, at.path)),
                })?
                .map_err(wrong_input)?;
            let seen = out.sensors.entry(r.sensor).or_default();
            seen.photos += 1;
            seen.evidence.add(&tracing::info_span!("fringe").in_scope(|| measure(&image)));
        }
        put_json(env.store(), env.scope(), MEASURE_KIND, &out, &Names::NONE)
    }
}

impl TaskKind for FitTask {
    fn info(&self) -> KindInfo {
        info(FIT_KIND)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let (inventory, component, excluded) = inputs(input, env)?;
        let mut all: BTreeMap<SensorId, Seen> = BTreeMap::new();
        for name in input.inputs.get(2..).unwrap_or(&[]) {
            let m: Measured = get_json(env.store(), name, MEASURE_KIND)?;
            for (sensor, seen) in m.sensors {
                let to = all.entry(sensor).or_default();
                to.photos += seen.photos;
                to.evidence.add(&seen.evidence);
            }
        }
        let mut out = Fringes::default();
        for (sensor, photos) in by_sensor(&inventory, &excluded, &component) {
            let seen = all.remove(&sensor).unwrap_or_default();
            let size = photos.first().map_or((0, 0), |r| (r.content.width, r.content.height));
            let label =
                inventory.sensor(sensor).map_or_else(|| sensor.to_string(), |s| s.sensor.label.clone());
            let of = SensorFringe { label, photos: seen.photos, size, fringe: fit(&seen.evidence) };
            out.add(sensor, of, photos.iter().map(|r| r.id));
        }
        put_json(env.store(), env.scope(), FIT_KIND, &out, &Names::NONE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each photo takes the shifts of its own sensor, also where the sensors' photos alternate, and
    /// a photo of a sensor with none is read as it is.
    #[test]
    fn a_photo_takes_the_shifts_of_its_sensor_only() {
        let lens = |red: f64| Fringe { red: [red, 0.0, 0.0], blue: [0.0; 3] };
        let mut all = Fringes::default();
        for (sensor, fringe, images) in
            [(7, Some(lens(0.002)), [40, 2, 9]), (3, None, [1, 8, 41]), (5, Some(lens(-0.001)), [30, 3, 5])]
        {
            let seen =
                SensorFringe { label: format!("camera {sensor}"), photos: 3, size: (3000, 4000), fringe };
            all.add(SensorId(sensor), seen, images.into_iter().map(ImageId));
        }
        let red: Vec<Option<f64>> =
            [1, 2, 3, 5, 8, 9, 30, 40, 41, 42].map(|i| all.of(i).map(|f| f.red[0])).to_vec();
        let (a, b) = (Some(0.002), Some(-0.001));
        assert_eq!(red, [None, a, b, b, None, a, b, a, None, None]);
        // The report's shifts are at the frame corner, 2,500 pixels from the centre.
        let report = all.corrected();
        assert_eq!(report.len(), 2, "{report:?}");
        assert_eq!(report[1], "camera 7: red +5.0 px, blue +0.0 px at the frame corner");
    }
}
