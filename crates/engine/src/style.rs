//! Line style table. Geometry is baked; styling is a small uniform table the
//! shader indexes per segment, so switching summer/winter or filtering trail
//! difficulty is a 1.5 KB buffer update, not a geometry rebuild.

use pack::vector::class;

pub const MAX_STYLES: usize = 32;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StyleTable {
    pub color: [[f32; 4]; MAX_STYLES],
    pub casing: [[f32; 4]; MAX_STYLES],
    /// width px, casing px, max distance m, enabled
    pub params: [[f32; 4]; MAX_STYLES],
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Season {
    Summer,
    Winter,
}

/// Style slot for a feature (class, sub). 0 = never drawn.
pub fn style_index(cls: u8, sub: u8) -> u32 {
    match cls {
        class::PATH => match sub {
            0 => 1,
            1 => 2,
            2 | 3 => 3,
            _ => 4,
        },
        class::TRACK => 5,
        class::ROAD => match sub {
            1 => 6,
            2 | 3 => 7,
            _ => 8,
        },
        class::AERIALWAY => match sub {
            3 => 10,
            _ => 9,
        },
        class::PISTE => match sub {
            1 => 11,
            2 => 12,
            _ => 13,
        },
        class::SKITOUR => 14,
        class::RAILWAY => 15,
        _ => 0,
    }
}

pub fn build(season: Season) -> StyleTable {
    let mut t = StyleTable { color: [[0.0; 4]; MAX_STYLES], casing: [[0.0; 4]; MAX_STYLES], params: [[0.0; 4]; MAX_STYLES] };
    let dark = [0.05, 0.05, 0.05, 0.55];
    let white = [1.0, 1.0, 1.0, 0.85];
    let summer = season == Season::Summer;
    let mut set = |i: usize, color: [f32; 4], casing: [f32; 4], width: f32, cw: f32, max_d: f32, on: bool| {
        t.color[i] = color;
        t.casing[i] = casing;
        t.params[i] = [width, cw, max_d, on as u8 as f32];
    };
    // paths by SAC scale: unknown, T1 yellow, T2-T3 red/white, T4-T6 blue/white
    set(1, [0.97, 0.95, 0.9, 1.0], dark, 1.5, 0.8, 12_000.0, summer);
    set(2, [1.0, 0.84, 0.1, 1.0], dark, 2.0, 0.9, 14_000.0, summer);
    set(3, [0.92, 0.12, 0.1, 1.0], white, 2.0, 0.9, 16_000.0, summer);
    set(4, [0.12, 0.35, 0.95, 1.0], white, 2.0, 0.9, 16_000.0, summer);
    set(5, [0.86, 0.66, 0.42, 1.0], dark, 1.6, 0.7, 14_000.0, summer);
    // roads
    set(6, [1.0, 0.62, 0.25, 1.0], dark, 3.5, 1.0, 80_000.0, true);
    set(7, [1.0, 0.88, 0.45, 1.0], dark, 2.6, 0.9, 40_000.0, true);
    set(8, [0.98, 0.98, 0.95, 1.0], dark, 1.8, 0.7, 15_000.0, true);
    // aerialways (all year)
    set(9, [0.06, 0.06, 0.08, 1.0], white, 1.8, 1.0, 30_000.0, true);
    set(10, [0.25, 0.25, 0.28, 1.0], white, 1.3, 0.8, 12_000.0, !summer);
    // pistes: blue / red / black
    set(11, [0.1, 0.42, 1.0, 1.0], white, 3.0, 0.8, 30_000.0, !summer);
    set(12, [0.95, 0.12, 0.12, 1.0], white, 3.0, 0.8, 30_000.0, !summer);
    set(13, [0.05, 0.05, 0.05, 1.0], white, 3.0, 0.8, 30_000.0, !summer);
    set(14, [0.15, 0.8, 0.85, 1.0], dark, 2.0, 0.8, 20_000.0, !summer);
    // railways (incl. Hungerburgbahn funicular)
    set(15, [0.35, 0.35, 0.4, 1.0], white, 2.2, 0.8, 40_000.0, true);
    t
}
