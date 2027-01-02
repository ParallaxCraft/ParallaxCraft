//! `parallaxcraft-cli view`: the view commands (app subplan §3.5 "Each view action has a
//! command"). A CLI call has no session: it takes the view state it starts from (`--state`, a
//! JSON file with a view state or the result of an earlier `view` call; none: an empty view) and
//! prints the result with the new state, which the next call takes. It never reaches a view in
//! another process. The MCP session runs the same commands on its own view (`mcp.rs`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use parallaxcraft_client::EngineClient;
use parallaxcraft_commands::moves::AxisView;
use parallaxcraft_commands::view::{
    PointColour, SurfaceDisplay, ViewCamera, ViewCommand, ViewResult, ViewState,
};
use parallaxcraft_pipeline::text::decode_text;
use parallaxcraft_view3d::scene::{self, Scene};

/// The view to start from: a view state, or the result of an earlier call, in a JSON file.
#[derive(Debug, clap::Args)]
pub struct Start {
    /// A JSON file with the view state to start from, or the result of an earlier `view` call
    /// (its `state`); none: an empty view.
    #[arg(long, value_name = "FILE")]
    state: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum ViewCli {
    /// Show a product (by its header, or the start of it) in the view; it does not become
    /// current. The first products shown are framed.
    Show {
        project: PathBuf,
        product: String,
        /// Hide the other products first.
        #[arg(long)]
        alone: bool,
        #[command(flatten)]
        from: Start,
    },
    /// Stop showing a product.
    Hide {
        project: PathBuf,
        product: String,
        #[command(flatten)]
        from: Start,
    },
    /// Set the camera: the eye, the target and the up direction as `x,y,z`.
    Camera {
        project: PathBuf,
        #[arg(long, value_parser = vector, allow_hyphen_values = true)]
        eye: [f64; 3],
        #[arg(long, value_parser = vector, allow_hyphen_values = true)]
        target: [f64; 3],
        #[arg(long, value_parser = vector, allow_hyphen_values = true, default_value = "0,0,1")]
        up: [f64; 3],
        /// The vertical field of view in degrees.
        #[arg(long, default_value_t = 50.0)]
        fov_deg: f64,
        #[command(flatten)]
        from: Start,
    },
    /// Turn the model about the target: to the right about the screen's up, then toward the
    /// viewer (positive raises the eye), in degrees.
    Orbit {
        project: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        right_deg: f64,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        up_deg: f64,
        #[command(flatten)]
        from: Start,
    },
    /// Move the eye toward the target: 2 halves the distance, 0.5 doubles it.
    Zoom {
        project: PathBuf,
        factor: f64,
        #[command(flatten)]
        from: Start,
    },
    /// A fixed axis view: front, back, right, left, top or bottom.
    Axis {
        project: PathBuf,
        #[arg(value_parser = axis)]
        axis: AxisView,
        #[command(flatten)]
        from: Start,
    },
    /// Frame the drawn products, from the same direction.
    Fit {
        project: PathBuf,
        #[command(flatten)]
        from: Start,
    },
    /// Replace the selection (keys of the shown products' items).
    Select {
        project: PathBuf,
        keys: Vec<String>,
        #[command(flatten)]
        from: Start,
    },
    /// Colour the points of the shown dense clouds by colour, confidence or height (tie points are
    /// in their colours in the photos, `colour`), and draw the
    /// faces of the shown surfaces plain, shaded or wire (`--surface`); at least one of the two.
    Mode {
        project: PathBuf,
        #[arg(value_parser = point_colour)]
        points: Option<PointColour>,
        /// How the faces of the shown surfaces are drawn: plain, shaded or wire.
        #[arg(long, value_parser = surface_display)]
        surface: Option<SurfaceDisplay>,
        #[command(flatten)]
        from: Start,
    },
    /// Set the section cut: the plane through `--point` with the normal `--normal` (toward the
    /// side kept), as `x,y,z`; with neither, the plane through the target facing the view.
    /// `--off` removes it.
    Cut {
        project: PathBuf,
        #[arg(long, value_parser = vector, allow_hyphen_values = true)]
        point: Option<[f64; 3]>,
        #[arg(long, value_parser = vector, allow_hyphen_values = true)]
        normal: Option<[f64; 3]>,
        #[arg(long, conflicts_with_all = ["point", "normal"])]
        off: bool,
        #[command(flatten)]
        from: Start,
    },
    /// Turn the inside view on (the eye steps to the target, the turn looks around from there)
    /// or off (it steps back out): `on` or `off`.
    Inside {
        project: PathBuf,
        #[arg(value_parser = on_off, action = clap::ArgAction::Set)]
        on: bool,
        #[command(flatten)]
        from: Start,
    },
    /// Show the view and what it draws of each shown product.
    State {
        project: PathBuf,
        #[command(flatten)]
        from: Start,
    },
    /// Render the view to a PNG image, as the 3D view draws it.
    Render {
        project: PathBuf,
        /// The PNG file to write.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 800)]
        width: u32,
        #[arg(long, default_value_t = 600)]
        height: u32,
        #[command(flatten)]
        from: Start,
    },
}

fn vector(text: &str) -> Result<[f64; 3], String> {
    let v: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    <[f64; 3]>::try_from(v).map_err(|_| format!("three numbers x,y,z, not {text}"))
}

fn point_colour(text: &str) -> Result<PointColour, String> {
    serde_json::from_value(serde_json::Value::String(text.to_string()))
        .map_err(|_| format!("colour, confidence or height, not {text}"))
}

fn surface_display(text: &str) -> Result<SurfaceDisplay, String> {
    serde_json::from_value(serde_json::Value::String(text.to_string()))
        .map_err(|_| format!("plain, shaded or wire, not {text}"))
}

fn on_off(text: &str) -> Result<bool, String> {
    match text {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("on or off, not {text}")),
    }
}

fn axis(text: &str) -> Result<AxisView, String> {
    serde_json::from_value(serde_json::Value::String(text.to_string()))
        .map_err(|_| format!("front, back, right, left, top or bottom, not {text}"))
}

/// The view state of a `--state` file: a view state, or a result with one.
fn read_state(path: &Path) -> Result<ViewState, String> {
    let text = std::fs::read(path)
        .and_then(|bytes| decode_text(&bytes))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    let value = match value.get("state") {
        Some(state) if value.get("command").is_some() => state.clone(),
        _ => value,
    };
    serde_json::from_value(value).map_err(|e| format!("{} holds no view state: {e}", path.display()))
}

/// The view command of a subcommand, with its view state read.
pub fn command_of(cli: ViewCli) -> Result<ViewCommand, String> {
    let abs = |p: PathBuf| std::path::absolute(&p).unwrap_or(p);
    let state = |from: Start| from.state.as_deref().map(read_state).transpose();
    Ok(match cli {
        ViewCli::Show { project, product, alone, from } => {
            ViewCommand::ViewShow { project: abs(project), product, alone, state: state(from)? }
        }
        ViewCli::Hide { project, product, from } => {
            ViewCommand::ViewHide { project: abs(project), product, state: state(from)? }
        }
        ViewCli::Camera { project, eye, target, up, fov_deg, from } => ViewCommand::ViewCamera {
            project: abs(project),
            camera: ViewCamera { eye, target, up, fov_deg },
            state: state(from)?,
        },
        ViewCli::Orbit { project, right_deg, up_deg, from } => {
            ViewCommand::ViewOrbit { project: abs(project), right_deg, up_deg, state: state(from)? }
        }
        ViewCli::Zoom { project, factor, from } => {
            ViewCommand::ViewZoom { project: abs(project), factor, state: state(from)? }
        }
        ViewCli::Axis { project, axis, from } => {
            ViewCommand::ViewAxis { project: abs(project), axis, state: state(from)? }
        }
        ViewCli::Fit { project, from } => ViewCommand::ViewFit { project: abs(project), state: state(from)? },
        ViewCli::Select { project, keys, from } => {
            ViewCommand::ViewSelect { project: abs(project), keys, state: state(from)? }
        }
        ViewCli::Mode { project, points, surface, from } => {
            ViewCommand::ViewMode { project: abs(project), points, surface, state: state(from)? }
        }
        ViewCli::Cut { project, point, normal, off, from } => {
            ViewCommand::ViewCut { project: abs(project), point, normal, off, state: state(from)? }
        }
        ViewCli::Inside { project, on, from } => {
            ViewCommand::ViewInside { project: abs(project), on, state: state(from)? }
        }
        ViewCli::State { project, from } => {
            ViewCommand::ViewState { project: abs(project), state: state(from)? }
        }
        ViewCli::Render { project, out, width, height, from } => ViewCommand::ViewRender {
            project: abs(project),
            out: abs(out),
            width,
            height,
            state: state(from)?,
        },
    })
}

/// Runs a view command on a new scene, from the view state it gives; `software`: the GPU is off,
/// so `view render` draws on a software adapter.
pub fn run(mut command: ViewCommand, client: &mut dyn EngineClient, software: bool) -> ViewResult {
    let start = command.take_state().unwrap_or_default();
    let mut scene = Scene::default();
    scene.software = software;
    scene::run(&command, start, &mut scene, &mut |q| client.query(q))
}

/// Prints the result of a view command and gives its exit code.
pub fn finish(result: &ViewResult) -> ExitCode {
    crate::print_json(result);
    crate::exit_code(result.status)
}
