#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Coordinate systems and local frames (plans/fv/platform.md §3.3 row `parallaxcraft-georef`).
//!
//! This is its first part (M1-04): the conversions that pair selection by position needs
//! (plans/fv/sparse.md §5.3 "By position"), from WGS 84 latitude, longitude, and ellipsoid
//! height to geocentric coordinates, and from geocentric coordinates to a local east-north-up
//! frame. Own formulas for WGS 84 (the fallback of trial T-CRS-0, platform §3.2.6, which may
//! replace them later). Datums, map projections, and geoid grids come in M3-02.
//!
//! Layer 1: no file or network access, no clock.

/// The WGS 84 ellipsoid: semi-major axis in metres.
pub const WGS84_A: f64 = 6_378_137.0;
/// The WGS 84 flattening.
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;

/// The first eccentricity squared of WGS 84.
fn e2() -> f64 {
    WGS84_F * (2.0 - WGS84_F)
}

/// A point on WGS 84: latitude and longitude in degrees, height above the ellipsoid in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geodetic {
    pub latitude: f64,
    pub longitude: f64,
    pub height: f64,
}

impl Geodetic {
    /// The geocentric (earth-centred, earth-fixed) coordinates in metres.
    pub fn to_geocentric(self) -> [f64; 3] {
        let (lat, lon) = (self.latitude.to_radians(), self.longitude.to_radians());
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        let e2 = e2();
        // The radius of curvature in the prime vertical.
        let n = WGS84_A / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        [
            (n + self.height) * cos_lat * cos_lon,
            (n + self.height) * cos_lat * sin_lon,
            (n * (1.0 - e2) + self.height) * sin_lat,
        ]
    }
}

/// A local east-north-up frame: its origin on WGS 84, the east axis along the parallel, the
/// north axis along the meridian, and the up axis along the ellipsoid normal at the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFrame {
    origin: [f64; 3],
    /// The rows are the east, north, and up axes in geocentric coordinates.
    axes: [[f64; 3]; 3],
}

impl LocalFrame {
    /// The frame at a point.
    pub fn at(origin: Geodetic) -> Self {
        let (lat, lon) = (origin.latitude.to_radians(), origin.longitude.to_radians());
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        Self {
            origin: origin.to_geocentric(),
            axes: [
                [-sin_lon, cos_lon, 0.0],
                [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
                [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
            ],
        }
    }

    /// East, north, and up of geocentric coordinates, in metres.
    pub fn of_geocentric(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]];
        self.axes.map(|a| a[0] * d[0] + a[1] * d[1] + a[2] * d[2])
    }

    /// East, north, and up of a point on WGS 84, in metres.
    pub fn of(&self, p: Geodetic) -> [f64; 3] {
        self.of_geocentric(p.to_geocentric())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    /// The defining points of the ellipsoid: the equator at the prime meridian lies at the
    /// semi-major axis, the pole at the semi-minor axis b = a (1 - f); a height adds along the
    /// normal. Guards the formula and the sign of each axis.
    #[test]
    fn geocentric_of_defining_points() {
        let g = |latitude, longitude, height| Geodetic { latitude, longitude, height }.to_geocentric();
        let b = WGS84_A * (1.0 - WGS84_F);
        assert!(close(g(0.0, 0.0, 0.0), [WGS84_A, 0.0, 0.0], 1e-6));
        assert!(close(g(0.0, 90.0, 10.0), [0.0, WGS84_A + 10.0, 0.0], 1e-6));
        assert!(close(g(90.0, 0.0, 0.0), [0.0, 0.0, b], 1e-6));
        assert!(close(g(-90.0, 0.0, 5.0), [0.0, 0.0, -b - 5.0], 1e-6));
    }

    /// A point north, east, and above the origin lands on the right axes, and the frame keeps
    /// lengths (its axes are orthonormal).
    #[test]
    fn local_frame_axes() {
        let o = Geodetic { latitude: 59.9, longitude: 10.7, height: 100.0 };
        let f = LocalFrame::at(o);
        let up = f.of(Geodetic { height: 150.0, ..o });
        assert!(close(up, [0.0, 0.0, 50.0], 1e-6), "{up:?}");
        let north = f.of(Geodetic { latitude: 59.9001, ..o });
        assert!(north[1] > 11.0 && north[0].abs() < 1e-6 && north[2].abs() < 0.01, "{north:?}");
        let east = f.of(Geodetic { longitude: 10.7001, ..o });
        assert!(east[0] > 5.0 && east[1].abs() < 0.01 && east[2].abs() < 0.01, "{east:?}");
        let p = [1234.5, -987.0, 4321.0];
        let q = f.of_geocentric([f.origin[0] + p[0], f.origin[1] + p[1], f.origin[2] + p[2]]);
        let len = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((len(p) - len(q)).abs() < 1e-6);
    }
}
