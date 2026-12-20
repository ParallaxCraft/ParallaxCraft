//! The `gpu` run setting (plans/speed.md §S2 rule 7; D34): `auto`, `off`, one device, or a list
//! of devices (plans/fv/jobs.md §4.7 "GPU slots": one slot per physical GPU). One schema for the
//! workflow file, the CLI, MCP and the GUI; the default is `auto`.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// The separator of the devices of a list in the setting's text (`pci:0000:01:00.0, pci:...`).
pub const LIST_SEPARATOR: char = ',';

/// Which GPU a run uses for the stages that have a GPU kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuSetting {
    /// The best real GPU of the node that passes the self-test: a discrete GPU before an
    /// integrated one; a software adapter never. With none, the stages run their CPU kernels and
    /// say why. One device, also on a node with several.
    #[default]
    Auto,
    /// No GPU: every stage runs its CPU kernel, with the same task keys as a build without GPU
    /// kernels.
    Off,
    /// One device, by its id or by a name that only one device has (`doctor` lists both), with
    /// `@<backend>` only through that backend ([`pinned_backend`]). A device that is not
    /// present is refused before the job starts, with the device list.
    Device(String),
    /// Two or more devices, each named as [`GpuSetting::Device`] and each checked the same way;
    /// each is one GPU slot with its own GPU-memory budget and device lease. Never two names of
    /// one physical GPU.
    Devices(Vec<String>),
}

impl GpuSetting {
    /// The canonical text of the setting (the workflow file and the CLI); a list is its devices
    /// joined by `, `.
    pub fn as_text(&self) -> Cow<'_, str> {
        match self {
            GpuSetting::Auto => Cow::Borrowed("auto"),
            GpuSetting::Off => Cow::Borrowed("off"),
            GpuSetting::Device(name) => Cow::Borrowed(name),
            GpuSetting::Devices(names) => Cow::Owned(names.join(", ")),
        }
    }

    /// Whether the setting allows a GPU at all.
    pub fn allows_gpu(&self) -> bool {
        !matches!(self, GpuSetting::Off)
    }

    /// Whether the setting names its device or devices (a list or one), which must be present.
    pub fn names_devices(&self) -> bool {
        matches!(self, GpuSetting::Device(_) | GpuSetting::Devices(_))
    }

    /// The setting of each device it names, one [`GpuSetting::Device`] each; the setting itself
    /// when it names no list.
    pub fn each(&self) -> Vec<GpuSetting> {
        match self {
            GpuSetting::Devices(names) => names.iter().cloned().map(GpuSetting::Device).collect(),
            other => vec![other.clone()],
        }
    }

    /// The setting of `names`: one device, or a list of two or more.
    pub fn of_devices(names: Vec<String>) -> Result<Self, BadSetting> {
        let text = names.join(", ");
        let mut seen = std::collections::BTreeSet::new();
        for name in &names {
            device_name(name).ok_or_else(|| BadSetting(text.clone()))?;
            if !seen.insert(name.as_str()) {
                return Err(BadSetting(text));
            }
        }
        match names.len() {
            0 => Err(BadSetting(text)),
            1 => Ok(GpuSetting::Device(names.into_iter().next().unwrap_or_default())),
            _ => Ok(GpuSetting::Devices(names)),
        }
    }
}

/// The compute backends a device name can pin with `<device>@<backend>`.
pub const BACKENDS: [&str; 3] = ["vulkan", "dx12", "metal"];

/// A device name as the device it names and the backend it pins: `pci:0000:01:00.0@dx12` is
/// that device through DirectX 12 only. A run's GPU slot names its device so, with the backend
/// the run opened it through, so its tasks keep that backend for the rest of the run (pxc-7xw2).
/// A name with no known backend after its last `@` pins none.
pub fn pinned_backend(name: &str) -> (&str, Option<&str>) {
    match name.rsplit_once('@') {
        Some((device, backend)) if !device.is_empty() && BACKENDS.contains(&backend) => {
            (device, Some(backend))
        }
        _ => (name, None),
    }
}

/// `name` as one device name of the setting: trimmed, not empty, not a keyword, no control
/// character, not longer than a device name can be.
fn device_name(name: &str) -> Option<&str> {
    let t = name.trim();
    let bad = t.is_empty()
        || t.len() > 256
        || t.chars().any(char::is_control)
        || t.contains(LIST_SEPARATOR)
        || matches!(t, "auto" | "off");
    (!bad && t == name).then_some(t)
}

/// A setting text that is no setting: empty, longer than a device name can be, or a list with
/// an empty, repeated or keyword entry.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "not a gpu setting: {0:?} (auto, off, a device from `parallaxcraft doctor`, or devices separated by commas)"
)]
pub struct BadSetting(pub String);

impl FromStr for GpuSetting {
    type Err = BadSetting;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let t = text.trim();
        match t {
            "auto" => Ok(GpuSetting::Auto),
            "off" => Ok(GpuSetting::Off),
            "" => Err(BadSetting(text.to_string())),
            _ => {
                let names: Vec<String> = t.split(LIST_SEPARATOR).map(|n| n.trim().to_string()).collect();
                GpuSetting::of_devices(names).map_err(|_| BadSetting(text.to_string()))
            }
        }
    }
}

impl fmt::Display for GpuSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_text())
    }
}

impl Serialize for GpuSetting {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.as_text())
    }
}

impl<'de> Deserialize<'de> for GpuSetting {
    /// The text of the setting, or a list of device names (a TOML or JSON array).
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Form {
            Text(String),
            List(Vec<String>),
        }
        match Form::deserialize(d)? {
            Form::Text(text) => text.parse().map_err(serde::de::Error::custom),
            Form::List(names) => GpuSetting::of_devices(names).map_err(serde::de::Error::custom),
        }
    }
}

/// The node setting whether the CPU may take a GPU step's task in place of a busy GPU
/// (plans/fv/jobs.md §4.7 "the CPU beside the GPUs"; D34.1: the reference app offers this
/// choice): `on` (the default: the speed rule gives a task its CPU variant only when the measured
/// speeds say it ends first) or `off` (a GPU step's tasks wait for a GPU).
pub const CPU_IN_GPU_STEPS_VARIABLE: &str = "PARALLAXCRAFT_CPU_IN_GPU_STEPS";

/// The setting that this process was given (the app's Preferences GPU page), over the variable.
static CPU_IN_GPU_STEPS: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

/// Gives this process the setting (the Preferences GPU page); `None`: the variable decides
/// again, else the default.
pub fn set_cpu_in_gpu_steps(on: Option<bool>) {
    *CPU_IN_GPU_STEPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = on;
}

/// Whether the CPU may take a GPU step's task beside the GPUs: the setting this process was
/// given, else [`CPU_IN_GPU_STEPS_VARIABLE`] (`on`, `off`; empty or `auto` is the default, on);
/// anything else is an error that names the setting, never taken for the default.
pub fn cpu_in_gpu_steps() -> Result<bool, String> {
    if let Some(on) = *CPU_IN_GPU_STEPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Ok(on);
    }
    match std::env::var(CPU_IN_GPU_STEPS_VARIABLE) {
        Err(_) => Ok(true),
        Ok(text) => match text.trim() {
            "" | "auto" | "on" => Ok(true),
            "off" => Ok(false),
            other => Err(format!("{CPU_IN_GPU_STEPS_VARIABLE}={other}: not on, off or auto")),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list form round-trips through its text and its array form, and a list with an
    /// empty, repeated or keyword entry is refused (else `a,,b` or `a, a` would name one device
    /// twice, or `auto, x` would mix the automatic choice into a list).
    #[test]
    fn a_device_list_parses_and_bad_lists_are_refused() {
        let two: GpuSetting = "pci:0000:01:00.0, pci:0000:02:00.0".parse().unwrap();
        assert_eq!(two, GpuSetting::Devices(vec!["pci:0000:01:00.0".into(), "pci:0000:02:00.0".into()]));
        assert_eq!(two.to_string().parse::<GpuSetting>().unwrap(), two);
        assert_eq!(two.each().len(), 2);
        let one: GpuSetting = " NVIDIA GeForce RTX 4090 ".parse().unwrap();
        assert_eq!(one, GpuSetting::Device("NVIDIA GeForce RTX 4090".into()));
        for bad in ["a,,b", "a, a", "auto, a", "a, off", ",", "a,"] {
            assert!(bad.parse::<GpuSetting>().is_err(), "{bad}");
        }
        #[derive(Deserialize)]
        struct File {
            gpu: GpuSetting,
        }
        let file: File = toml::from_str("gpu = [\"pci:0000:01:00.0\", \"pci:0000:02:00.0\"]").unwrap();
        assert_eq!(file.gpu, two);
        let file: File = toml::from_str("gpu = [\"pci:0000:01:00.0\"]").unwrap();
        assert_eq!(file.gpu, GpuSetting::Device("pci:0000:01:00.0".into()));
        assert!(toml::from_str::<File>("gpu = []").is_err());
    }
}
