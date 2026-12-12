#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TorusCoordinates {
    pub x: usize,
    pub y: usize,
    pub z: Option<usize>,
}

impl TorusCoordinates {
    pub fn new_2d(x: usize, y: usize) -> Self {
        Self {
            x,
            y,
            z: None,
        }
    }

    pub fn new_3d(x: usize, y: usize, z: usize) -> Self {
        Self {
            x,
            y,
            z: Some(z),
        }
    }

    pub fn is_3d(&self) -> bool {
        self.z.is_some()
    }

    pub fn linear_index(&self, dims: &TorusDimensions) -> usize {
        match self.z {
            Some(z) => z * dims.width * dims.height + self.y * dims.width + self.x,
            None => self.y * dims.width + self.x,
        }
    }

    pub fn from_linear(index: usize, dims: &TorusDimensions) -> Self {
        match dims.depth {
            Some(depth) => {
                let z = index / (dims.width * dims.height);
                let rem = index % (dims.width * dims.height);
                let y = rem / dims.width;
                let x = rem % dims.width;
                Self::new_3d(x, y, z % depth)
            }
            None => {
                let y = index / dims.width;
                let x = index % dims.width;
                Self::new_2d(x, y)
            }
        }
    }

    pub fn neighbors(&self, dims: &TorusDimensions) -> Vec<(TorusCoordinates, usize)> {
        let mut result = Vec::new();
        let axes = if self.z.is_some() { 3 } else { 2 };
        for axis in 0..axes {
            if let Some(c) = self.neighbor(dims, axis, true) {
                result.push((c, axis));
            }
            if let Some(c) = self.neighbor(dims, axis, false) {
                result.push((c, axis));
            }
        }
        result
    }

    /// Neighbor along `axis` in the given direction.
    ///
    /// Returns `None` when `axis` is out of range (>= axis_count) or when the
    /// corresponding dimension is degenerate (size 0), instead of panicking.
    pub fn neighbor(&self, dims: &TorusDimensions, axis: usize, positive: bool) -> Option<TorusCoordinates> {
        match axis {
            0 => {
                let x = wrap_neighbor(self.x, dims.width, positive)?;
                Some(TorusCoordinates { x, y: self.y, z: self.z })
            }
            1 => {
                let y = wrap_neighbor(self.y, dims.height, positive)?;
                Some(TorusCoordinates { x: self.x, y, z: self.z })
            }
            2 => {
                let depth = dims.depth.unwrap_or(1);
                let z_val = self.z.unwrap_or(0);
                let z = wrap_neighbor(z_val, depth, positive)?;
                Some(TorusCoordinates { x: self.x, y: self.y, z: Some(z) })
            }
            _ => None,
        }
    }
}

/// Wrap `current` around a dimension of size `size`.
///
/// Returns `None` for a degenerate (zero-sized) dimension instead of
/// dividing by zero.
fn wrap_neighbor(current: usize, size: usize, positive: bool) -> Option<usize> {
    if size == 0 {
        return None;
    }
    if positive {
        Some((current + 1) % size)
    } else {
        Some((current + size - 1) % size)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorusDimensions {
    pub width: usize,
    pub height: usize,
    pub depth: Option<usize>,
}

impl TorusDimensions {
    pub fn new_2d(width: usize, height: usize) -> Self {
        if width == 0 || height == 0 {
            panic!("TorusDimensions::new_2d: width and height must be > 0 (got {width}x{height})");
        }
        Self { width, height, depth: None }
    }

    pub fn new_3d(width: usize, height: usize, depth: usize) -> Self {
        if width == 0 || height == 0 || depth == 0 {
            panic!(
                "TorusDimensions::new_3d: width, height, and depth must be > 0 (got {width}x{height}x{depth})"
            );
        }
        Self { width, height, depth: Some(depth) }
    }

    /// Validate that every dimension is non-zero.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 {
            return Err("width must be > 0".into());
        }
        if self.height == 0 {
            return Err("height must be > 0".into());
        }
        if let Some(d) = self.depth {
            if d == 0 {
                return Err("depth must be > 0".into());
            }
        }
        Ok(())
    }

    pub fn total_nodes(&self) -> usize {
        match self.depth {
            Some(d) => self.width * self.height * d,
            None => self.width * self.height,
        }
    }

    pub fn axis_count(&self) -> usize {
        if self.depth.is_some() { 3 } else { 2 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::*;

    #[rstest]
    fn test_2d_coordinates() {
        let c = TorusCoordinates::new_2d(1, 2);
        assert_eq!(c.x, 1);
        assert_eq!(c.y, 2);
        assert!(c.z.is_none());
        assert!(!c.is_3d());
    }

    #[rstest]
    fn test_3d_coordinates() {
        let c = TorusCoordinates::new_3d(1, 2, 3);
        assert_eq!(c.x, 1);
        assert_eq!(c.y, 2);
        assert_eq!(c.z, Some(3));
        assert!(c.is_3d());
    }

    #[rstest]
    fn test_2d_linear_index() {
        let dims = TorusDimensions::new_2d(4, 3);
        let c = TorusCoordinates::new_2d(2, 1);
        assert_eq!(c.linear_index(&dims), 6);
    }

    #[rstest]
    fn test_3d_linear_index() {
        let dims = TorusDimensions::new_3d(4, 3, 2);
        let c = TorusCoordinates::new_3d(2, 1, 1);
        assert_eq!(c.linear_index(&dims), 18);
    }

    #[rstest]
    fn test_from_linear_2d() {
        let dims = TorusDimensions::new_2d(4, 3);
        let c = TorusCoordinates::from_linear(6, &dims);
        assert_eq!(c, TorusCoordinates::new_2d(2, 1));
    }

    #[rstest]
    fn test_from_linear_3d() {
        let dims = TorusDimensions::new_3d(4, 3, 2);
        let c = TorusCoordinates::from_linear(18, &dims);
        assert_eq!(c, TorusCoordinates::new_3d(2, 1, 1));
    }

    #[rstest]
    fn test_2d_neighbors_interior() {
        let dims = TorusDimensions::new_2d(4, 4);
        let c = TorusCoordinates::new_2d(1, 1);
        let neighbors = c.neighbors(&dims);
        assert_eq!(neighbors.len(), 4);
        let coords: Vec<_> = neighbors.into_iter().map(|(coord, _)| coord).collect();
        assert!(coords.contains(&TorusCoordinates::new_2d(2, 1)));
        assert!(coords.contains(&TorusCoordinates::new_2d(0, 1)));
        assert!(coords.contains(&TorusCoordinates::new_2d(1, 2)));
        assert!(coords.contains(&TorusCoordinates::new_2d(1, 0)));
    }

    #[rstest]
    fn test_2d_neighbors_wrap() {
        let dims = TorusDimensions::new_2d(3, 3);
        let c = TorusCoordinates::new_2d(0, 0);
        let right = c.neighbor(&dims, 0, true).unwrap();
        let left = c.neighbor(&dims, 0, false).unwrap();
        let down = c.neighbor(&dims, 1, true).unwrap();
        let up = c.neighbor(&dims, 1, false).unwrap();
        assert_eq!(right, TorusCoordinates::new_2d(1, 0));
        assert_eq!(left, TorusCoordinates::new_2d(2, 0));
        assert_eq!(down, TorusCoordinates::new_2d(0, 1));
        assert_eq!(up, TorusCoordinates::new_2d(0, 2));
    }

    #[rstest]
    fn test_3d_neighbors() {
        let dims = TorusDimensions::new_3d(3, 3, 3);
        let c = TorusCoordinates::new_3d(1, 1, 1);
        let neighbors = c.neighbors(&dims);
        assert_eq!(neighbors.len(), 6);
        let coords: Vec<_> = neighbors.into_iter().map(|(coord, _)| coord).collect();
        assert!(coords.contains(&TorusCoordinates::new_3d(2, 1, 1)));
        assert!(coords.contains(&TorusCoordinates::new_3d(0, 1, 1)));
        assert!(coords.contains(&TorusCoordinates::new_3d(1, 2, 1)));
        assert!(coords.contains(&TorusCoordinates::new_3d(1, 0, 1)));
        assert!(coords.contains(&TorusCoordinates::new_3d(1, 1, 2)));
        assert!(coords.contains(&TorusCoordinates::new_3d(1, 1, 0)));
    }

    #[rstest]
    fn test_3d_neighbors_wrap() {
        let dims = TorusDimensions::new_3d(3, 3, 3);
        let c = TorusCoordinates::new_3d(0, 0, 0);
        assert_eq!(
            c.neighbor(&dims, 0, false).unwrap(),
            TorusCoordinates::new_3d(2, 0, 0)
        );
        assert_eq!(
            c.neighbor(&dims, 1, false).unwrap(),
            TorusCoordinates::new_3d(0, 2, 0)
        );
        assert_eq!(
            c.neighbor(&dims, 2, false).unwrap(),
            TorusCoordinates::new_3d(0, 0, 2)
        );
        assert_eq!(
            c.neighbor(&dims, 2, true).unwrap(),
            TorusCoordinates::new_3d(0, 0, 1)
        );
    }

    #[rstest]
    fn test_neighbor_out_of_range_axis_returns_none() {
        let dims = TorusDimensions::new_2d(3, 3);
        let c = TorusCoordinates::new_2d(0, 0);
        // axis 2 is valid on a 2D torus (z defaults to 0/1); only axis >= 3 is out of range
        assert!(c.neighbor(&dims, 3, true).is_none());
        assert!(c.neighbor(&dims, 7, false).is_none());
    }

    #[rstest]
    fn test_zero_dimension_does_not_panic() {
        // A degenerate dimension must not divide by zero.
        let dims = TorusDimensions { width: 0, height: 3, depth: None };
        let c = TorusCoordinates::new_2d(0, 0);
        assert!(c.neighbor(&dims, 0, true).is_none());
        assert!(c.neighbor(&dims, 1, true).is_some());
        assert!(dims.validate().is_err());
        assert!(TorusDimensions::new_2d(4, 3).validate().is_ok());
    }

    #[test]
    #[should_panic(expected = "must be > 0")]
    fn test_new_2d_rejects_zero_dimension() {
        let _ = TorusDimensions::new_2d(0, 3);
    }

    #[test]
    #[should_panic(expected = "must be > 0")]
    fn test_new_3d_rejects_zero_depth() {
        let _ = TorusDimensions::new_3d(3, 3, 0);
    }

    #[rstest]
    fn test_dimensions_total_nodes_2d() {
        let dims = TorusDimensions::new_2d(4, 3);
        assert_eq!(dims.total_nodes(), 12);
    }

    #[rstest]
    fn test_dimensions_total_nodes_3d() {
        let dims = TorusDimensions::new_3d(4, 3, 2);
        assert_eq!(dims.total_nodes(), 24);
    }

    #[rstest]
    fn test_dimensions_axis_count() {
        assert_eq!(TorusDimensions::new_2d(4, 3).axis_count(), 2);
        assert_eq!(TorusDimensions::new_3d(4, 3, 2).axis_count(), 3);
    }
}
