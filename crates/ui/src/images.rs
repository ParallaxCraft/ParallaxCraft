//! The image list and the file report (app subplan §6.5 pane table, row "Image list";
//! plans/plan.md §3.1 principle 12: a project with 10,000 images opens at once).
//!
//! A list draws only the rows on the screen and asks the engine only for the pages that hold
//! them, in bounded pages; it keeps a bounded number of pages. Each answer carries the
//! generation it was asked in (a project open or a refresh starts a new one): a late answer for
//! an older generation never replaces the new state.

use std::collections::BTreeMap;
use std::ops::Range;

use parallaxcraft_client::{FileRow, ImageRow, QueryResult, Status};

/// Rows in one page.
pub const PAGE: u64 = 200;
/// Pages kept at most.
pub const KEPT_PAGES: usize = 8;

/// A row of a paged list: how it comes out of a query answer.
pub trait PagedRow: Sized {
    /// The total and the rows of a page answer.
    fn split(answer: QueryResult) -> (Option<u64>, Vec<Self>);
}

impl PagedRow for ImageRow {
    fn split(answer: QueryResult) -> (Option<u64>, Vec<Self>) {
        (answer.image_total, answer.images)
    }
}

impl PagedRow for FileRow {
    fn split(answer: QueryResult) -> (Option<u64>, Vec<Self>) {
        (answer.file_total, answer.files)
    }
}

/// The image list.
pub type ImageList = Paged<ImageRow>;
/// The file report of the inventory.
pub type FileList = Paged<FileRow>;

/// The rows a list holds.
#[derive(Clone, Debug)]
pub struct Paged<T> {
    generation: u64,
    /// The number of rows, or none: not known yet (no answer, or no inventory).
    pub total: Option<u64>,
    pages: BTreeMap<u64, Vec<T>>,
    /// Pages asked for and not answered, in this generation.
    asked: BTreeMap<u64, ()>,
    /// The reason of the last refused page.
    pub problem: Option<String>,
}

impl<T> Default for Paged<T> {
    fn default() -> Self {
        Self { generation: 0, total: None, pages: BTreeMap::new(), asked: BTreeMap::new(), problem: None }
    }
}

impl<T: PagedRow> Paged<T> {
    /// Forgets every row: a new project, or new images. Answers asked before are dropped.
    pub fn reset(&mut self) {
        *self = Self { generation: self.generation + 1, ..Self::default() };
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The pages to ask for so that the rows of `visible` can be drawn: only those that hold
    /// them, and not those asked already. While the total is not known, the first page.
    pub fn wanted(&mut self, visible: Range<u64>) -> Vec<u64> {
        let pages = match self.total {
            None => 0..1,
            Some(0) => 0..0,
            Some(total) => {
                let end = visible.end.min(total);
                (visible.start / PAGE)..end.div_ceil(PAGE)
            }
        };
        let want: Vec<u64> =
            pages.filter(|p| !self.pages.contains_key(p) && !self.asked.contains_key(p)).collect();
        for p in &want {
            self.asked.insert(*p, ());
        }
        want
    }

    /// Takes the answer for `page` asked in `generation`. A late answer (another generation) is
    /// dropped. The pages farthest from this one go first when more than [`KEPT_PAGES`] are kept.
    pub fn take(&mut self, generation: u64, page: u64, answer: QueryResult) -> bool {
        if generation != self.generation {
            return false;
        }
        self.asked.remove(&page);
        if answer.status != Status::Ok {
            self.problem = answer.reasons.first().cloned();
            return true;
        }
        let (total, rows) = T::split(answer);
        self.total = total;
        if total.is_some() {
            self.pages.insert(page, rows);
        }
        while self.pages.len() > KEPT_PAGES {
            let far = self.pages.keys().copied().max_by_key(|p| p.abs_diff(page));
            if let Some(far) = far {
                self.pages.remove(&far);
            }
        }
        true
    }

    /// The row at an index, if its page is held.
    pub fn row(&self, index: u64) -> Option<&T> {
        self.pages.get(&(index / PAGE)).and_then(|p| p.get(usize::try_from(index % PAGE).ok()?))
    }

    /// The number of pages held.
    pub fn held_pages(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(total: u64, page: u64) -> QueryResult {
        let mut r = QueryResult::new("images.list", Status::Ok);
        r.image_total = Some(total);
        r.images = (page * PAGE..((page + 1) * PAGE).min(total))
            .map(|i| ImageRow {
                id: i.to_string(),
                label: format!("IMG_{i}"),
                path: format!("IMG_{i}.JPG"),
                width: 4000,
                height: 3000,
                eligible: true,
                excluded: false,
                source_missing: false,
                outcome: "ok".into(),
                sensor: "1".into(),
                quality: Default::default(),
                sharpness: None,
                blur_px: None,
                thumbnail: String::new(),
            })
            .collect();
        r
    }

    /// Of 10,000 images only the pages of the visible rows are asked for and kept; scrolling
    /// far keeps the number of pages bounded.
    #[test]
    fn only_the_pages_of_visible_rows_are_asked_for_and_kept_bounded() {
        let mut list = ImageList::default();
        let g = list.generation();
        assert_eq!(list.wanted(0..30), [0], "the first page gives the total");
        assert!(list.take(g, 0, page(10_000, 0)));
        assert_eq!(list.wanted(150..230), [1], "rows 200 to 229 are on page 1");
        assert!(list.wanted(150..230).is_empty(), "asked once");
        for p in 2..30 {
            let rows = p * PAGE..p * PAGE + 20;
            assert_eq!(list.wanted(rows), [p]);
            list.take(g, p, page(10_000, p));
            assert!(list.held_pages() <= KEPT_PAGES);
        }
        assert!(list.row(29 * PAGE + 3).is_some());
        assert!(list.row(0).is_none(), "a far page was let go");
    }

    /// An answer asked before a reset (another project, a refresh) is dropped.
    #[test]
    fn a_late_answer_is_dropped() {
        let mut list = ImageList::default();
        let old = list.generation();
        list.wanted(0..10);
        list.reset();
        assert!(!list.take(old, 0, page(50, 0)));
        assert_eq!(list.total, None, "still not known");
        assert!(list.row(0).is_none());
    }
}
