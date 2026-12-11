//! Tile residency: which tiles are requested / resident, slot allocation in
//! the GPU texture arrays, LRU eviction and request prioritization.

use geo::TileId;
use pack::{Layer, PackIndex};
use std::collections::HashMap;

#[derive(Copy, Clone, Debug)]
pub enum State {
    Requested,
    Ready { slot: u32, last_used: u64 },
    Failed,
}

#[derive(Clone, Debug)]
pub struct TileRequest {
    pub layer: Layer,
    pub id: TileId,
    pub start: u64,
    pub end: u64,
}

pub struct LayerCache {
    pub layer: Layer,
    pub index: Option<PackIndex>,
    pub states: HashMap<TileId, State>,
    free: Vec<u32>,
    pub capacity: u32,
    pub in_flight: usize,
    /// (priority, id) wanted this frame; lower priority value = sooner
    wanted: Vec<(f64, TileId)>,
}

impl LayerCache {
    pub fn new(layer: Layer, capacity: u32) -> Self {
        Self { layer, index: None, states: HashMap::new(), free: (0..capacity).rev().collect(), capacity, in_flight: 0, wanted: Vec::new() }
    }

    pub fn has(&self, id: &TileId) -> bool {
        self.index.as_ref().is_some_and(|i| i.contains(id))
    }

    /// Deepest tile in the pack that is `id` or one of its ancestors.
    pub fn best_available(&self, id: &TileId) -> Option<TileId> {
        let idx = self.index.as_ref()?;
        let mut t = *id;
        loop {
            if idx.contains(&t) {
                return Some(t);
            }
            t = t.parent()?;
        }
    }

    /// Deepest *resident* tile that is `id` or an ancestor; marks it used.
    pub fn ready_ancestor(&mut self, id: &TileId, frame: u64) -> Option<(TileId, u32)> {
        let mut t = *id;
        loop {
            if let Some(State::Ready { slot, last_used }) = self.states.get_mut(&t) {
                *last_used = frame;
                return Some((t, *slot));
            }
            t = t.parent()?;
        }
    }

    pub fn is_ready(&self, id: &TileId) -> bool {
        matches!(self.states.get(id), Some(State::Ready { .. }))
    }

    /// Want `id` and every missing ancestor (coarse fallbacks load first).
    pub fn want(&mut self, id: TileId, distance: f64) {
        let mut t = Some(id);
        while let Some(c) = t {
            if !self.has(&c) {
                t = c.parent();
                continue;
            }
            match self.states.get(&c) {
                None => self.wanted.push((c.z as f64 * 1e7 + distance, c)),
                Some(State::Ready { .. }) => break,
                _ => {}
            }
            t = c.parent();
        }
    }

    /// Take up to `max` requests; evicts LRU tiles (not used this frame) to make room.
    /// Returns (requests, evicted tiles).
    pub fn take_requests(&mut self, max: usize, frame: u64) -> (Vec<TileRequest>, Vec<TileId>) {
        let mut out = Vec::new();
        let mut evicted = Vec::new();
        let Some(index) = self.index.as_ref() else { return (out, evicted) };
        let mut wanted = std::mem::take(&mut self.wanted);
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        wanted.dedup_by_key(|w| w.1);
        for (_, id) in wanted {
            if out.len() >= max {
                break;
            }
            if self.states.contains_key(&id) {
                continue;
            }
            // reserve capacity: free slots minus tiles already in flight
            if self.free.len() <= self.in_flight + out.len() {
                let victim = self
                    .states
                    .iter()
                    .filter_map(|(t, s)| match s {
                        State::Ready { last_used, .. } if *last_used + 2 < frame && t.z > 8 => Some((*last_used, *t)),
                        _ => None,
                    })
                    .min();
                match victim {
                    Some((_, t)) => {
                        if let Some(State::Ready { slot, .. }) = self.states.remove(&t) {
                            self.free.push(slot);
                        }
                        evicted.push(t);
                    }
                    None => break,
                }
            }
            let Some(e) = index.get(&id) else { continue };
            let r = index.byte_range(e);
            self.states.insert(id, State::Requested);
            out.push(TileRequest { layer: self.layer.clone(), id, start: r.start, end: r.end });
        }
        self.in_flight += out.len();
        (out, evicted)
    }

    /// Called when data arrived; returns the slot to upload into.
    pub fn complete(&mut self, id: TileId, frame: u64) -> Option<u32> {
        self.in_flight = self.in_flight.saturating_sub(1);
        let slot = self.free.pop()?;
        self.states.insert(id, State::Ready { slot, last_used: frame });
        Some(slot)
    }

    pub fn fail(&mut self, id: TileId) {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.states.insert(id, State::Failed);
    }

    pub fn resident(&self) -> usize {
        self.states.values().filter(|s| matches!(s, State::Ready { .. })).count()
    }
}
