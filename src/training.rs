#[cfg(all(target_os = "wasi", target_env = "p1"))]
use crate::ItemProgress;
use crate::analytic_v6::plan::{BatchPlan, build_batch_plans};
use crate::analytic_v6::worker::{BatchGradientFn, with_gradients};
use crate::cosine_annealing::CosineAnnealingLR;
use crate::dataset::{
    FSRSItem, FSRSReview, FreeableItems, WeightedFSRSItem, outlier_bucket_decisions,
    recency_weighted_fsrs_items, stable_order_by_length,
};
use crate::error::Result;
use crate::model::{FSRS, ModelConfig, ModelVersion};
use crate::parameter_clipper::clip_parameters_in_place;
use crate::parameter_initialization::{
    InitialReview, initialize_stability_from_first_reviews, initialize_stability_parameters,
    smooth_and_fill,
};
use crate::parameter_initialization_fsrs7::smooth_initial_stabilities_fsrs7;
use crate::{DEFAULT_PARAMETERS, FSRS6_DEFAULT_PARAMETERS, FSRSError};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[path = "training_card_prefixes.rs"]
mod card_prefixes;
#[path = "training_card_prefixes_v6.rs"]
mod card_prefixes_v6;
#[path = "training_v6.rs"]
mod training_v6;
#[path = "training_v7.rs"]
mod training_v7;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[path = "training_windowed.rs"]
mod windowed;
pub use card_prefixes::compute_parameters_from_card_prefixes;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
use windowed::train_fsrs7_windowed;

const PENALTY_GRAD_LEN: usize = training_v7::GRAD_LEN;
const ADAM_BETA_1: f32 = 0.70;
const ADAM_BETA_2: f32 = 0.98;
const ADAM_EPSILON: f32 = 1e-8;
const MIN_ITEMS_TO_TRAIN: usize = 64;
// Per-version training defaults, used when no TrainingConfig is passed and when one leaves
// learning_rate or num_epochs at 0. FSRS-6 keeps the values TrainingConfig::default() used to hold.
//
// FSRS-7 stops after `FSRS7_MAX_STEPS` optimizer steps per user instead of running a fixed number
// of passes over the data. Collections differ 1000x in size (1.2k to 1.35M predictions in
// anki-revlogs-10k), so a pass count gives the smallest ones ~20 steps and the largest ~20 000:
// the huge ones are over-trained and the small ones are not. Spending a fixed step budget on a
// shorter, faster schedule (a bigger learning rate, NAdam, decoupled anchor decay) is up to 2.2x
// faster on large collections, and a collection with fewer batches than the budget keeps its own
// `FSRS7_NUM_EPOCHS` passes, so nothing gets slower.
const FSRS7_LEARNING_RATE: f64 = 0.024;
const FSRS7_NUM_EPOCHS: usize = 9;
/// Optimizer steps per user: the stopping rule, and the horizon of the cosine schedule.
/// `FSRS7_NUM_EPOCHS` bounds it for collections with fewer batches than steps.
const FSRS7_MAX_STEPS: usize = 400;
/// Predictions per batch. Halving the batch doubles the number of updates per step budget, which the
/// optimizer's own sweep liked best at this step count (a median collection is ~1.5x faster than at
/// 512 for +2e-4 mean log loss; a collection of long cards, where the 8-card groups are mostly
/// padding, is about the same speed).
const FSRS7_BATCH_SIZE: usize = 192;
const FSRS7_WEIGHT_DECAY: f64 = 8e-4;
const FSRS6_LEARNING_RATE: f64 = 4e-2;
const FSRS6_NUM_EPOCHS: usize = 5;
const FSRS6_BATCH_SIZE: usize = 512;

type SchedulePenaltyFn = fn(&[f32], usize, bool) -> (f64, [f64; PENALTY_GRAD_LEN]);
type L2PenaltyFn = fn(&[f32], &[f32], usize, usize, f64, &[f32]) -> (f64, Vec<f32>);

fn l2_penalty_weight(version: ModelVersion) -> f64 {
    match version {
        ModelVersion::Fsrs6 => training_v6::PENALTY_W_L2,
        ModelVersion::Fsrs7 => training_v7::PENALTY_W_L2,
    }
}

fn schedule_penalty_fn(version: ModelVersion) -> SchedulePenaltyFn {
    match version {
        ModelVersion::Fsrs6 => training_v6::maybe_schedule_penalty_value_and_grad,
        ModelVersion::Fsrs7 => training_v7::maybe_schedule_penalty_value_and_grad,
    }
}

fn validation_schedule_penalty_value(
    _version: ModelVersion,
    _w: &[f32],
    _batch_size: usize,
    _enable_sched_penalties: bool,
) -> f64 {
    0.0
}

fn l2_penalty_fn(version: ModelVersion) -> L2PenaltyFn {
    match version {
        ModelVersion::Fsrs6 => training_v6::l2_penalty_value_and_grad,
        ModelVersion::Fsrs7 => training_v7::l2_penalty_value_and_grad,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum TrainingObjective {
    ProbabilityLogLoss,
    HardClassificationCost {
        costs: RecallClassificationCosts,
        decision_boundary: f32,
        decision_sharpness: f32,
    },
}

pub(crate) fn weighted_binary_cross_entropy(
    retrievability: &[f32],
    labels: &[f32],
    weights: &[f32],
) -> f32 {
    let mut loss = 0.0;
    let mut weight_sum = 0.0;
    for ((&r, &label), &weight) in retrievability.iter().zip(labels).zip(weights) {
        let r = r.clamp(0.0001, 0.9999);
        loss += (label * r.ln() + (1.0 - label) * (1.0 - r).ln()) * weight;
        weight_sum += weight;
    }
    -loss / weight_sum
}

#[derive(Debug, Default, Clone)]
pub struct ProgressState {
    pub epoch: usize,
    pub epoch_total: usize,
    pub items_processed: usize,
    pub items_total: usize,
    /// Items of the last epoch that training stops short of (see `items_past_step_budget`).
    pub items_skipped: usize,
}

#[derive(Debug, Default)]
pub struct CombinedProgressState {
    pub want_abort: bool,
    pub splits: Vec<ProgressState>,
    finished: bool,
}

impl CombinedProgressState {
    pub fn new_shared() -> Arc<Mutex<Self>> {
        Default::default()
    }

    pub(crate) fn reset(&mut self, splits: Vec<ProgressState>) {
        self.splits = splits;
        self.finished = false;
    }

    pub(crate) fn mark_finished(&mut self) {
        self.finished = true;
    }

    pub fn current(&self) -> usize {
        self.splits.iter().map(|s| s.current()).sum()
    }

    pub fn total(&self) -> usize {
        self.splits.iter().map(|s| s.total()).sum()
    }

    pub const fn finished(&self) -> bool {
        self.finished
    }
}

#[derive(Clone)]
pub struct ProgressCollector {
    pub state: Arc<Mutex<CombinedProgressState>>,
    /// The index of the split we should update.
    pub index: usize,
}

impl ProgressCollector {
    pub fn new(state: Arc<Mutex<CombinedProgressState>>, index: usize) -> Self {
        Self { state, index }
    }
    fn render_train(
        &mut self,
        epoch: usize,
        epoch_total: usize,
        items_processed: usize,
        items_total: usize,
        items_skipped: usize,
    ) -> bool {
        let mut info = self.state.lock().unwrap();
        let split = &mut info.splits[self.index];
        split.epoch = epoch;
        split.epoch_total = epoch_total;
        split.items_processed = items_processed;
        split.items_total = items_total;
        split.items_skipped = items_skipped;
        !info.want_abort
    }
}

impl ProgressState {
    pub const fn current(&self) -> usize {
        self.epoch.saturating_sub(1) * self.items_total + self.items_processed
    }

    pub const fn total(&self) -> usize {
        self.epoch_total * self.items_total - self.items_skipped
    }
}

/// Hyperparameters used when training FSRS parameters.
///
/// `num_epochs` and `learning_rate` set to 0 (the default) mean the model version's own
/// default: at most 9 passes, capped by a 400-step budget, and 0.024 for FSRS-7; 5 passes and
/// 0.04 for FSRS-6.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingConfig {
    /// 0 means the model version's default.
    pub num_epochs: usize,
    /// 0 means the model version's default.
    pub batch_size: usize,
    pub seed: u64,
    /// 0.0 means the model version's default.
    pub learning_rate: f64,
    pub max_seq_len: usize,
    pub gamma: f64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            num_epochs: 0,
            batch_size: 0,
            seed: 2023,
            learning_rate: 0.0,
            max_seq_len: 256,
            gamma: 1.0,
        }
    }
}

fn validate_training_config(config: &TrainingConfig) -> Result<()> {
    if !config.learning_rate.is_finite() || !config.gamma.is_finite() {
        return Err(FSRSError::InvalidInput);
    }
    Ok(())
}

fn apply_training_config(
    config: &mut InternalTrainingConfig,
    custom: Option<TrainingConfig>,
    model_version: ComputeParametersVersion,
) {
    let (default_epochs, default_learning_rate, default_batch_size) = match model_version {
        ComputeParametersVersion::Fsrs6 => {
            (FSRS6_NUM_EPOCHS, FSRS6_LEARNING_RATE, FSRS6_BATCH_SIZE)
        }
        ComputeParametersVersion::Fsrs7 => {
            (FSRS7_NUM_EPOCHS, FSRS7_LEARNING_RATE, FSRS7_BATCH_SIZE)
        }
    };
    config.num_epochs = default_epochs;
    config.learning_rate = default_learning_rate;
    config.batch_size = default_batch_size;
    if let Some(custom) = custom {
        config.num_epochs = if custom.num_epochs == 0 {
            default_epochs
        } else {
            custom.num_epochs
        };
        config.batch_size = if custom.batch_size == 0 {
            default_batch_size
        } else {
            custom.batch_size
        };
        config.seed = custom.seed;
        config.learning_rate = if custom.learning_rate == 0.0 {
            default_learning_rate
        } else {
            custom.learning_rate
        };
        config.max_seq_len = custom.max_seq_len;
        config.gamma = custom.gamma;
    }
}

#[derive(Debug, Clone)]
pub(crate) struct InternalTrainingConfig {
    pub model: ModelConfig,
    pub enable_sched_penalties: bool,
    pub num_epochs: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub learning_rate: f64,
    pub max_seq_len: usize,
    pub gamma: f64,
}

impl InternalTrainingConfig {
    fn new(model: ModelConfig) -> Self {
        Self {
            model,
            enable_sched_penalties: false,
            num_epochs: 9,
            batch_size: 512,
            seed: 2023,
            learning_rate: 0.0118,
            max_seq_len: 256,
            gamma: 1.0,
        }
    }

    fn with_enable_sched_penalties(mut self, enabled: bool) -> Self {
        self.enable_sched_penalties = enabled;
        self
    }
}

pub(crate) fn calculate_average_recall(items: &[FSRSItem]) -> f32 {
    calculate_average_recall_from_items(items.iter())
}

fn calculate_average_recall_from_items<'a>(items: impl Iterator<Item = &'a FSRSItem>) -> f32 {
    let (total_recall, total_reviews) = items
        .map(|item| item.current())
        .fold((0u32, 0u32), |(sum, count), review| {
            (sum + (review.rating > 1) as u32, count + 1)
        });
    if total_reviews == 0 {
        return 0.0;
    }
    total_recall as f32 / total_reviews as f32
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComputeParametersVersion {
    Fsrs6,
    #[default]
    Fsrs7,
}

/// Relative costs used by FSRS recall-classifier training.
///
/// A positive decision means that the card is predicted to be recalled. The
/// costs are normalized over the training set, so only their ratio affects
/// fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecallClassificationCosts {
    /// Cost of predicting recalled when the answer is `Again`.
    pub false_positive: f32,
    /// Cost of predicting forgotten when the answer is `Hard`, `Good`, or `Easy`.
    pub false_negative: f32,
}

impl Default for RecallClassificationCosts {
    fn default() -> Self {
        Self {
            false_positive: 1.0,
            false_negative: 1.0,
        }
    }
}

impl RecallClassificationCosts {
    fn validate(self) -> Result<()> {
        if self.false_positive.is_finite()
            && self.false_positive > 0.0
            && self.false_negative.is_finite()
            && self.false_negative > 0.0
        {
            Ok(())
        } else {
            Err(FSRSError::InvalidInput)
        }
    }

    fn for_item(self, item: &FSRSItem) -> f32 {
        if item.current().rating == 1 {
            self.false_positive
        } else {
            self.false_negative
        }
    }
}

/// Configuration for fitting FSRS parameters to make a binary recall decision.
#[derive(Clone, Debug, PartialEq)]
pub struct RecallClassifierTrainingConfig {
    /// Relative costs for the two kinds of classification error.
    pub costs: RecallClassificationCosts,
    /// Fixed retrievability boundary used to classify a review as recalled.
    pub decision_boundary: f32,
    /// Steepness of the surrogate gradient around the hard decision boundary.
    pub decision_sharpness: f32,
    /// Optional valid FSRS parameters used to warm-start optimization.
    pub initial_parameters: Option<Vec<f32>>,
}

impl Default for RecallClassifierTrainingConfig {
    fn default() -> Self {
        Self {
            costs: RecallClassificationCosts::default(),
            decision_boundary: 0.5,
            decision_sharpness: 20.0,
            initial_parameters: None,
        }
    }
}

impl RecallClassifierTrainingConfig {
    fn validate(&self) -> Result<()> {
        self.costs.validate()?;
        if self.decision_boundary.is_finite()
            && self.decision_boundary > 0.0
            && self.decision_boundary < 1.0
            && self.decision_sharpness.is_finite()
            && self.decision_sharpness > 0.0
        {
            Ok(())
        } else {
            Err(FSRSError::InvalidInput)
        }
    }
}

/// Input parameters for computing FSRS parameters
#[derive(Clone, Debug)]
pub struct ComputeParametersInput {
    /// The training set containing review history
    pub train_set: Vec<FSRSItem>,
    /// Optional card id for each training item, aligned by index with `train_set`.
    ///
    /// When provided for FSRS-7 optimization, all surviving prefix items from
    /// the same card can be trained as one expanding window.
    pub card_ids: Option<Vec<i64>>,
    /// Optional progress tracking
    pub progress: Option<Arc<Mutex<CombinedProgressState>>>,
    /// Whether to enable short-term memory parameters
    pub enable_short_term: bool,
    /// Whether to enable FSRS-7 schedule penalties (penalty 1 & 2)
    pub enable_sched_penalties: bool,
    /// Target parameter version to optimize.
    pub model_version: ComputeParametersVersion,
    /// Number of relearning steps
    pub num_relearning_steps: Option<usize>,
    /// Optional hyperparameters; None preserves version-specific branch defaults.
    pub training_config: Option<TrainingConfig>,
}

impl Default for ComputeParametersInput {
    fn default() -> Self {
        Self {
            train_set: Vec::new(),
            card_ids: None,
            progress: None,
            enable_short_term: true,
            enable_sched_penalties: false,
            model_version: ComputeParametersVersion::default(),
            num_relearning_steps: None,
            training_config: None,
        }
    }
}

fn should_validate_epoch(_epoch: usize, _total_epochs: usize, use_windowed: bool) -> bool {
    !use_windowed
}

fn normalize_for_model_version(
    train_set: Vec<FSRSItem>,
    model_version: ComputeParametersVersion,
) -> Vec<FSRSItem> {
    match model_version {
        ComputeParametersVersion::Fsrs6 => train_set
            .into_iter()
            .map(|mut item| {
                for review in &mut item.reviews {
                    review.delta_t = fsrs6_elapsed_days(review.delta_t);
                }
                item
            })
            .collect(),
        ComputeParametersVersion::Fsrs7 => train_set
            .into_iter()
            .map(|mut item| {
                for review in &mut item.reviews {
                    review.delta_t = review.delta_t.max(0.0);
                }
                item
            })
            .collect(),
    }
}

fn attach_card_ids(
    train_set: Vec<FSRSItem>,
    card_ids: Option<Vec<i64>>,
) -> Result<Vec<WeightedFSRSItem>> {
    if let Some(card_ids) = card_ids {
        if card_ids.len() != train_set.len() {
            return Err(FSRSError::InvalidInput);
        }
        Ok(train_set
            .into_iter()
            .zip(card_ids)
            .map(|(item, card_id)| WeightedFSRSItem {
                weight: 0.0,
                item,
                card_id: Some(card_id),
            })
            .collect())
    } else {
        Ok(train_set
            .into_iter()
            .map(|item| WeightedFSRSItem {
                weight: 0.0,
                item,
                card_id: None,
            })
            .collect())
    }
}

/// FSRS-6 preprocessing: collect the initialization reviews and drop outliers.
///
/// Returns the same initialization set and training items as rounding every
/// history first and then running `prepare_training_data`, but only reads each
/// item's first long-term review. Whole-day rounding of complete histories is
/// left to batch layout.
fn prepare_fsrs6_training_data<T>(
    mut items: Vec<T>,
    first_long_term: impl Fn(&T) -> Option<FirstLongTermReview>,
) -> (Vec<InitialReview>, Vec<T>) {
    let first_reviews: Vec<_> = items.iter().map(first_long_term).collect();
    // Items with exactly one long-term review initialize the stabilities.
    let initial_reviews: Vec<_> = first_reviews
        .iter()
        .filter_map(|first| first.filter(|f| f.is_only).map(|f| f.review))
        .collect();
    if std::env::var("FSRS_NO_OUTLIER").is_ok() {
        let mut first_reviews = first_reviews.iter();
        items.retain(|_| !first_reviews.next().unwrap().is_some_and(|f| f.is_only));
        return (initial_reviews, items);
    }
    let decisions = outlier_bucket_decisions(initial_reviews.iter().map(|r| (r.rating, r.delta_t)));
    let initialization = decisions
        .kept_initialization_indices
        .iter()
        .map(|&i| initial_reviews[i])
        .collect();
    let outliers = decisions.removed_bucket_lookup();
    let mut first_reviews = first_reviews.iter();
    items.retain(|_| {
        first_reviews
            .next()
            .unwrap()
            .is_none_or(|f| !outliers.contains(f.review.rating, f.review.delta_t))
    });
    (initialization, items)
}

enum Fsrs6Initialization {
    Finished(Vec<f32>),
    Ready(Vec<f32>, HashMap<u32, u32>),
}

/// Initialize FSRS-6 and decide whether enough reviews remain for training.
fn initialize_fsrs6_training<T>(
    initial_reviews: Vec<InitialReview>,
    items: &[T],
    initial_parameters: Option<Vec<f32>>,
    current_rating: impl Fn(&T) -> u32,
) -> Result<Fsrs6Initialization> {
    if items.len() < 8 {
        return Ok(Fsrs6Initialization::Finished(
            initial_parameters.unwrap_or_else(|| FSRS6_DEFAULT_PARAMETERS.to_vec()),
        ));
    }

    let initialization_size = initial_reviews.len();
    let (total_recall, total_reviews) = items.iter().fold((0u32, 0u32), |(sum, count), item| {
        (sum + (current_rating(item) > 1) as u32, count + 1)
    });
    let average_recall = total_recall as f32 / total_reviews as f32;
    let (initial_stability, initial_rating_count) =
        initialize_stability_from_first_reviews(initial_reviews.into_iter(), average_recall)?;
    let initialized_parameters = initial_parameters.unwrap_or_else(|| {
        initial_stability
            .into_iter()
            .chain(FSRS6_DEFAULT_PARAMETERS[4..].iter().copied())
            .collect()
    });
    if items.len() == initialization_size || items.len() < MIN_ITEMS_TO_TRAIN {
        Ok(Fsrs6Initialization::Finished(initialized_parameters))
    } else {
        Ok(Fsrs6Initialization::Ready(
            initialized_parameters,
            initial_rating_count,
        ))
    }
}

/// Validate and smooth optimized FSRS-6 parameters for both input formats.
fn finalize_fsrs6_parameters(
    optimized: &[f32],
    initial_rating_count: &HashMap<u32, u32>,
) -> Result<Vec<f32>> {
    if optimized.iter().any(|parameter| !parameter.is_finite()) {
        return Err(FSRSError::InvalidInput);
    }
    let mut initial_stability = optimized[0..4]
        .iter()
        .enumerate()
        .map(|(index, &value)| (index as u32 + 1, value))
        .collect();
    let smoothed = smooth_and_fill(&mut initial_stability, initial_rating_count)?;
    Ok(smoothed
        .into_iter()
        .chain(optimized[4..].iter().copied())
        .collect())
}

#[derive(Clone, Copy)]
struct FirstLongTermReview {
    review: InitialReview,
    /// No later review of the item is long-term.
    is_only: bool,
}

/// The first review that is long-term after FSRS-6's whole-day rounding, i.e.
/// whose raw interval is at least half a day.
fn first_long_term_review(reviews: &[FSRSReview]) -> Option<FirstLongTermReview> {
    let mut long_term = reviews.iter().filter(|r| r.delta_t >= 0.5);
    let first = long_term.next()?;
    Some(FirstLongTermReview {
        review: InitialReview {
            rating: reviews[0].rating,
            delta_t: fsrs6_elapsed_days(first.delta_t),
            recalled: first.rating > 1,
        },
        is_only: long_term.next().is_none(),
    })
}

/// FSRS-6's whole-day rounding of an elapsed interval (`max(0).round()`).
#[inline]
pub(crate) fn fsrs6_elapsed_days(t: f32) -> f32 {
    let t = t.max(0.0);
    // Integer-day logs need no library rounding call.
    if t == t as u32 as f32 { t } else { t.round() }
}

/// Recency weights for training, in item (review-time) order. FSRS-7 uses srs-benchmark's
/// formula, `0.0667 + 0.9333 * (i / n)^11.25` (0-based `i`, denominator `n`), computed in f64
/// like srs-benchmark does. FSRS-6 keeps `0.25 + 0.75 * (i / (n - 1))^3`, which is srs-benchmark's
/// FSRS-6 formula.
/// x^11.25 = x^11 * x^(1/4) for x in [0, 1], with multiplications and square roots only: ~7x
/// faster than `powf`, and the same on every platform (IEEE rounds both exactly). After the f32
/// cast of the recency weight, the result equals the `powf` one except for 2 of 2.9e9 weights
/// checked (1 ulp).
fn pow_11_25(x: f64) -> f64 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    x8 * x2 * x * x.sqrt().sqrt()
}

fn fsrs7_recency_weight(index: usize, count: usize) -> f32 {
    let x = index as f64 / count.max(1) as f64;
    (0.0667 + 0.9333 * pow_11_25(x)) as f32
}

/// The recency weight of every item, filled in place: the weight is a function of the item's
/// index and the item count, so the training set only has to be built once.
fn recency_weighted_training_items(
    mut items: Vec<WeightedFSRSItem>,
    model_version: ComputeParametersVersion,
) -> Vec<WeightedFSRSItem> {
    let n = items.len();
    let fsrs6_length = (n as f32 - 1.0).max(1.0);
    for (idx, item) in items.iter_mut().enumerate() {
        item.weight = match model_version {
            ComputeParametersVersion::Fsrs7 => fsrs7_recency_weight(idx, n),
            ComputeParametersVersion::Fsrs6 => 0.25 + 0.75 * (idx as f32 / fsrs6_length).powi(3),
        };
    }
    items
}

fn normalized_classification_costs(
    costs: RecallClassificationCosts,
    items: &[WeightedFSRSItem],
) -> RecallClassificationCosts {
    let cost_sum = items
        .iter()
        .map(|item| costs.for_item(&item.item))
        .sum::<f32>();
    let scale = items.len() as f32 / cost_sum;
    RecallClassificationCosts {
        false_positive: costs.false_positive * scale,
        false_negative: costs.false_negative * scale,
    }
}

fn new_internal_training_config(
    enable_short_term: bool,
    enable_sched_penalties: bool,
    num_relearning_steps: Option<usize>,
) -> InternalTrainingConfig {
    InternalTrainingConfig::new(ModelConfig {
        freeze_initial_stability: !enable_short_term,
        initial_stability: None,
        initial_forgetting_curve: None,
        freeze_short_term_stability: !enable_short_term,
        num_relearning_steps: num_relearning_steps.unwrap_or(1),
    })
    .with_enable_sched_penalties(enable_sched_penalties)
}

fn reset_training_progress(
    progress: &Option<Arc<Mutex<CombinedProgressState>>>,
    epoch_total: usize,
    items_total: usize,
) {
    if let Some(progress) = progress {
        let progress_state = ProgressState {
            epoch_total,
            items_total,
            epoch: 0,
            items_processed: 0,
            items_skipped: 0,
        };
        progress.lock().unwrap().reset(vec![progress_state]);
    }
}

/// Computes optimized parameters for the FSRS model based on training data.
///
/// This function trains the model on the provided dataset and returns optimized parameters.
///
/// # Arguments
/// * `input` - Input parameters including the training dataset and configuration
///
/// # Returns
/// A `Result<Vec<f32>>` containing the optimized parameters
pub fn compute_parameters(input: ComputeParametersInput) -> Result<Vec<f32>> {
    compute_parameters_inner(
        input,
        None,
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        &mut |_| true,
    )
}

/// Computes FSRS-6 or FSRS-7 parameters and reports progress synchronously after each batch.
/// Returning `false` interrupts training. Runs that skip batch training emit no updates.
#[cfg(all(target_os = "wasi", target_env = "p1"))]
pub fn compute_parameters_with_progress<F>(
    input: ComputeParametersInput,
    mut observer: F,
) -> Result<Vec<f32>>
where
    F: FnMut(ItemProgress) -> bool,
{
    compute_parameters_inner(input, None, &mut observer)
}

/// Computes FSRS parameters with a binary-classification loss.
///
/// The forward loss is the realized false-positive and false-negative cost at
/// `config.decision_boundary`. A sigmoid straight-through gradient makes the
/// hard decision trainable. The returned parameters still produce continuous
/// retrievability, but fitting targets the final binary decision rather than
/// probability calibration.
pub fn compute_parameters_for_recall_classifier(
    input: ComputeParametersInput,
    config: RecallClassifierTrainingConfig,
) -> Result<Vec<f32>> {
    compute_parameters_inner(
        input,
        Some(config),
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        &mut |_| true,
    )
}

fn compute_parameters_inner(
    ComputeParametersInput {
        train_set,
        card_ids,
        progress,
        enable_short_term,
        enable_sched_penalties,
        model_version,
        num_relearning_steps,
        training_config,
        ..
    }: ComputeParametersInput,
    classifier_config: Option<RecallClassifierTrainingConfig>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
) -> Result<Vec<f32>> {
    if let Some(config) = &classifier_config {
        config.validate()?;
    }
    let initial_parameters = classifier_config
        .as_ref()
        .and_then(|config| config.initial_parameters.clone());
    let initial_parameters = initial_parameters
        .map(|parameters| {
            let expected_len = match model_version {
                ComputeParametersVersion::Fsrs6 => FSRS6_DEFAULT_PARAMETERS.len(),
                ComputeParametersVersion::Fsrs7 => DEFAULT_PARAMETERS.len(),
            };
            if parameters.len() == expected_len && parameters.iter().all(|value| value.is_finite())
            {
                Ok(parameters)
            } else {
                Err(FSRSError::InvalidInput)
            }
        })
        .transpose()?;
    let finish_progress = || {
        if let Some(progress) = &progress {
            // The progress state at completion time may not indicate completion, because:
            // - If there were fewer than 512 entries, render_train() will have never been called
            // - One or more of the splits may have ignored later epochs, if accuracy went backwards
            // Because of this, we need a separate finished flag.
            progress.lock().unwrap().mark_finished();
        }
    };

    if let Some(config) = &training_config {
        validate_training_config(config).inspect_err(|_| finish_progress())?;
    }
    // Every item needs a current review to predict, as in `evaluate`.
    if train_set.iter().any(|item| item.reviews.is_empty()) {
        finish_progress();
        return Err(FSRSError::InvalidInput);
    }
    let (dataset_for_initialization, train_set) =
        if model_version == ComputeParametersVersion::Fsrs7 {
            // FSRS-7 trains on every item, as in srs-benchmark: no outlier filter.
            // No pre-training, so no initialization set (see only_first_reviews below).
            (Vec::new(), attach_card_ids(train_set, card_ids)?)
        } else {
            prepare_fsrs6_training_data(attach_card_ids(train_set, card_ids)?, |item| {
                first_long_term_review(&item.item.reviews)
            })
        };
    let (initialized_parameters, fsrs6_initial_rating_count) = match model_version {
        ComputeParametersVersion::Fsrs6 => {
            match initialize_fsrs6_training(
                dataset_for_initialization,
                &train_set,
                initial_parameters,
                |item| item.item.current().rating,
            )
            .inspect_err(|_| finish_progress())?
            {
                Fsrs6Initialization::Finished(parameters) => {
                    finish_progress();
                    return Ok(parameters);
                }
                Fsrs6Initialization::Ready(parameters, rating_count) => {
                    (parameters, Some(rating_count))
                }
            }
        }
        // FSRS-7 has no parameter pre-training: it trains from the default parameters.
        ComputeParametersVersion::Fsrs7 => {
            let parameters = initial_parameters.unwrap_or_else(|| DEFAULT_PARAMETERS.to_vec());
            if train_set.len() < MIN_ITEMS_TO_TRAIN
                || train_set
                    .iter()
                    .all(|item| item.item.long_term_review_cnt() == 1)
            {
                finish_progress();
                return Ok(parameters);
            }
            (parameters, None)
        }
    };
    let mut config = new_internal_training_config(
        enable_short_term,
        enable_sched_penalties,
        num_relearning_steps,
    );
    let training_objective = classifier_config.as_ref().map_or(
        TrainingObjective::ProbabilityLogLoss,
        |classifier_config| TrainingObjective::HardClassificationCost {
            costs: normalized_classification_costs(classifier_config.costs, &train_set),
            decision_boundary: classifier_config.decision_boundary,
            decision_sharpness: classifier_config.decision_sharpness,
        },
    );
    apply_training_config(&mut config, training_config, model_version);
    let mut weighted_train_set = recency_weighted_training_items(train_set, model_version);
    weighted_train_set.retain(|item| item.item.reviews.len() <= config.max_seq_len);

    reset_training_progress(&progress, config.num_epochs, weighted_train_set.len());
    let optimized_parameters = train(
        weighted_train_set,
        &initialized_parameters,
        &config,
        training_objective,
        progress.clone().map(|p| ProgressCollector::new(p, 0)),
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        observer,
    )
    .inspect_err(|_e| {
        finish_progress();
    })?;

    finish_progress();

    match model_version {
        ComputeParametersVersion::Fsrs6 => {
            let initial_rating_count = fsrs6_initial_rating_count.expect("FSRS-6 rating count");
            finalize_fsrs6_parameters(&optimized_parameters, &initial_rating_count)
        }
        ComputeParametersVersion::Fsrs7 => {
            if optimized_parameters
                .iter()
                .any(|parameter| !parameter.is_finite())
            {
                return Err(FSRSError::InvalidInput);
            }
            let clamped_stability =
                smooth_initial_stabilities_fsrs7(optimized_parameters[0..4].try_into().unwrap())?;
            Ok(clamped_stability
                .into_iter()
                .chain(optimized_parameters[4..].iter().copied())
                .collect())
        }
    }
}

pub fn benchmark(
    ComputeParametersInput {
        train_set,
        card_ids,
        enable_short_term,
        enable_sched_penalties,
        model_version,
        num_relearning_steps,
        training_config,
        ..
    }: ComputeParametersInput,
) -> Vec<f32> {
    if let Some(config) = &training_config {
        validate_training_config(config).expect("invalid training configuration");
    }
    let train_set = normalize_for_model_version(train_set, model_version);
    if card_ids
        .as_ref()
        .is_some_and(|ids| ids.len() != train_set.len())
    {
        panic!("card_ids must be aligned with train_set");
    }
    let initialized_parameters = match model_version {
        ComputeParametersVersion::Fsrs6 => {
            let average_recall = calculate_average_recall(&train_set);
            let (initial_stability, _rating_count) =
                initialize_stability_parameters(&train_set, average_recall).unwrap();
            initial_stability
                .into_iter()
                .chain(FSRS6_DEFAULT_PARAMETERS[4..].iter().copied())
                .collect()
        }
        // FSRS-7 has no parameter pre-training: it trains from the default parameters.
        ComputeParametersVersion::Fsrs7 => DEFAULT_PARAMETERS.to_vec(),
    };
    let mut config = InternalTrainingConfig::new(ModelConfig {
        freeze_initial_stability: !enable_short_term,
        initial_stability: None,
        initial_forgetting_curve: None,
        freeze_short_term_stability: !enable_short_term,
        num_relearning_steps: num_relearning_steps.unwrap_or(1),
    })
    .with_enable_sched_penalties(enable_sched_penalties);
    // save RAM and speed up training
    config.max_seq_len = 64;
    apply_training_config(&mut config, training_config, model_version);
    let mut weighted_train_set = recency_weighted_training_items(
        attach_card_ids(train_set, card_ids).unwrap(),
        model_version,
    );
    weighted_train_set.retain(|item| item.item.reviews.len() <= config.max_seq_len);
    train(
        weighted_train_set,
        &initialized_parameters,
        &config,
        TrainingObjective::ProbabilityLogLoss,
        None,
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        &mut |_| true,
    )
    .unwrap()
}

#[derive(Debug)]
struct WindowedFSRSBatch {
    t_historys: Vec<f32>,
    r_historys: Vec<f32>,
    labels: Vec<f32>,
    weights: Vec<f32>,
    seq_len: usize,
    batch_size: usize,
    prediction_count: usize,
}

impl WindowedFSRSBatch {
    fn real_batch_size(&self) -> usize {
        self.prediction_count
    }

    fn grad(&self, w: &[f32], objective: TrainingObjective) -> [f32; 34] {
        let weights = objective_weights(objective, &self.labels, &self.weights, || {
            windowed_predictions(
                w,
                &self.t_historys,
                &self.r_historys,
                &self.weights,
                self.seq_len,
                self.batch_size,
            )
        });
        crate::analytic_v7::windowed_grad(
            w,
            &self.t_historys,
            &self.r_historys,
            &self.labels,
            &weights,
            self.seq_len,
            self.batch_size,
        )
    }

    fn analytic_bce_loss(&self, w: &[f32]) -> f64 {
        crate::analytic_v7::windowed_loss(
            w,
            &self.t_historys,
            &self.r_historys,
            &self.labels,
            &self.weights,
            self.seq_len,
            self.batch_size,
        )
    }
}

fn build_windowed_batches<I: FreeableItems>(
    mut items: I,
    batch_size: usize,
) -> Vec<WindowedFSRSBatch> {
    if (0..items.count()).all(|index| items.optional_card_id(index).is_none()) {
        // One prediction per card. Input order breaks ties between equal lengths.
        return stable_order_by_length(items.count(), |index| items.reviews(index).len())
            .chunks(batch_size)
            .map(|indices| {
                build_windowed_batch(&mut items, indices.iter().map(std::slice::from_ref))
            })
            .collect();
    }
    let mut cards: HashMap<i64, Vec<usize>> = HashMap::new();
    for index in 0..items.count() {
        cards.entry(items.card_id(index)).or_default().push(index);
    }
    let mut cards = cards.into_iter().collect::<Vec<_>>();
    cards.sort_by_cached_key(|(card_id, prefixes)| {
        let full_len = prefixes
            .iter()
            .map(|&index| items.reviews(index).len())
            .max()
            .unwrap_or(0);
        (full_len, *card_id)
    });

    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_predictions = 0usize;
    for (_card_id, mut prefixes) in cards {
        prefixes.sort_by_cached_key(|&index| items.reviews(index).len());
        if !current.is_empty() && current_predictions + prefixes.len() > batch_size {
            batches.push(build_windowed_batch(
                &mut items,
                current.iter().map(Vec::as_slice),
            ));
            current.clear();
            current_predictions = 0;
        }
        current_predictions += prefixes.len();
        current.push(prefixes);
    }
    if !current.is_empty() {
        batches.push(build_windowed_batch(
            &mut items,
            current.iter().map(Vec::as_slice),
        ));
    }
    batches
}

fn build_windowed_batch<'a>(
    items: &mut impl FreeableItems,
    cards: impl ExactSizeIterator<Item = &'a [usize]> + Clone,
) -> WindowedFSRSBatch {
    let prediction_count = cards.clone().map(|prefixes| prefixes.len()).sum();
    let real_card_count = cards.len();
    let batch_size = real_card_count.div_ceil(8) * 8;
    let seq_len = cards
        .clone()
        .filter_map(|prefixes| prefixes.last())
        .map(|&index| items.reviews(index).len())
        .max()
        .expect("windowed batch is empty");
    let mut t_historys = vec![0.0f32; seq_len * batch_size];
    let mut r_historys = vec![0.0f32; seq_len * batch_size];
    let mut labels = vec![0.0f32; seq_len * batch_size];
    let mut weights = vec![0.0f32; seq_len * batch_size];

    for (column, prefixes) in cards.enumerate() {
        let longest = *prefixes.last().expect("card has at least one prefix item");
        for (row, review) in items.reviews(longest).iter().enumerate() {
            let index = row * batch_size + column;
            t_historys[index] = review.delta_t.max(0.0);
            r_historys[index] = review.rating as f32;
        }
        for &prefix in prefixes {
            let reviews = items.reviews(prefix);
            let row = reviews.len() - 1;
            let index = row * batch_size + column;
            labels[index] = if reviews[row].rating == 1 { 0.0 } else { 1.0 };
            weights[index] = items.weight(prefix);
            items.release_reviews(prefix);
        }
    }

    WindowedFSRSBatch {
        t_historys,
        r_historys,
        labels,
        weights,
        seq_len,
        batch_size,
        prediction_count,
    }
}

#[derive(Clone)]
struct PrefixHostBatch {
    seq_len: usize,
    batch_size: usize,
    real_batch_size: usize,
    column_lengths: Vec<usize>,
    t_historys: Vec<f32>,
    r_historys: Vec<f32>,
    delta_ts: Vec<f32>,
    labels: Vec<f32>,
    weights: Vec<f32>,
    windowed: bool,
}

fn build_plain_prefix_batch(items: &[WeightedFSRSItem]) -> PrefixHostBatch {
    let batch_size = items.len();
    let seq_len = items
        .iter()
        .map(|item| item.item.reviews.len() - 1)
        .max()
        .unwrap_or(0);
    let mut t_historys = vec![0.0; seq_len * batch_size];
    let mut r_historys = vec![0.0; seq_len * batch_size];
    let mut delta_ts = Vec::with_capacity(batch_size);
    let mut labels = Vec::with_capacity(batch_size);
    let mut weights = Vec::with_capacity(batch_size);
    let mut column_lengths = Vec::with_capacity(batch_size);
    for (column, weighted_item) in items.iter().enumerate() {
        column_lengths.push(weighted_item.item.reviews.len() - 1);
        for (row, review) in weighted_item.item.history().enumerate() {
            let index = row * batch_size + column;
            t_historys[index] = review.delta_t;
            r_historys[index] = review.rating as f32;
        }
        let current = weighted_item.item.current();
        delta_ts.push(current.delta_t);
        labels.push(f32::from(current.rating > 1));
        weights.push(weighted_item.weight);
    }
    PrefixHostBatch {
        seq_len,
        batch_size,
        real_batch_size: batch_size,
        column_lengths,
        t_historys,
        r_historys,
        delta_ts,
        labels,
        weights,
        windowed: false,
    }
}

fn build_card_prefix_batch(cards: &[Vec<WeightedFSRSItem>]) -> PrefixHostBatch {
    let batch_size = cards.len();
    let seq_len = cards
        .iter()
        .map(|card| card.last().unwrap().item.reviews.len())
        .max()
        .unwrap_or(0);
    let real_batch_size = cards.iter().map(Vec::len).sum();
    let mut t_historys = vec![0.0; seq_len * batch_size];
    let mut r_historys = vec![0.0; seq_len * batch_size];
    let mut labels = vec![0.0; seq_len * batch_size];
    let mut weights = vec![0.0; seq_len * batch_size];
    let mut column_lengths = Vec::with_capacity(batch_size);
    for (column, card) in cards.iter().enumerate() {
        let reviews = &card.last().unwrap().item.reviews;
        column_lengths.push(reviews.len());
        for (row, review) in reviews.iter().enumerate() {
            let index = row * batch_size + column;
            t_historys[index] = review.delta_t;
            r_historys[index] = review.rating as f32;
        }
        for item in card {
            let row = item.item.reviews.len() - 1;
            let index = row * batch_size + column;
            labels[index] = f32::from(item.item.current().rating > 1);
            weights[index] = item.weight;
        }
    }
    PrefixHostBatch {
        seq_len,
        batch_size,
        real_batch_size,
        column_lengths,
        t_historys,
        r_historys,
        delta_ts: Vec::new(),
        labels,
        weights,
        windowed: true,
    }
}

fn build_fsrs6_batches(
    mut items: Vec<WeightedFSRSItem>,
    batch_size: usize,
) -> Vec<PrefixHostBatch> {
    if items.iter().all(|item| item.card_id.is_none()) {
        items.sort_by_cached_key(|item| item.item.reviews.len());
        return items
            .chunks(batch_size)
            .map(build_plain_prefix_batch)
            .collect();
    }
    let mut grouped = BTreeMap::<i64, Vec<WeightedFSRSItem>>::new();
    for item in items {
        grouped
            .entry(item.card_id.expect("checked card id"))
            .or_default()
            .push(item);
    }
    let mut cards = grouped
        .into_values()
        .map(|mut card| {
            card.sort_by_cached_key(|item| item.item.reviews.len());
            card
        })
        .collect::<Vec<_>>();
    cards.sort_by_cached_key(|card| card.last().unwrap().item.reviews.len());
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut predictions = 0;
    for card in cards {
        if !current.is_empty() && predictions + card.len() > batch_size {
            batches.push(build_card_prefix_batch(&current));
            current.clear();
            predictions = 0;
        }
        predictions += card.len();
        current.push(card);
    }
    if !current.is_empty() {
        batches.push(build_card_prefix_batch(&current));
    }
    batches
}

fn objective_weights<'a>(
    objective: TrainingObjective,
    labels: &[f32],
    weights: &'a [f32],
    predict: impl FnOnce() -> Vec<f32>,
) -> Cow<'a, [f32]> {
    match objective {
        TrainingObjective::ProbabilityLogLoss => Cow::Borrowed(weights),
        TrainingObjective::HardClassificationCost {
            costs,
            decision_boundary,
            decision_sharpness,
        } => {
            let mut adjusted = predict();
            for ((value, &label), &weight) in adjusted.iter_mut().zip(labels).zip(weights) {
                let prediction = value.clamp(0.0001, 0.9999);
                let soft =
                    1.0 / (1.0 + (-(prediction - decision_boundary) * decision_sharpness).exp());
                let slope = decision_sharpness * soft * (1.0 - soft);
                *value = if label > 0.5 {
                    weight * costs.false_negative * slope * prediction
                } else {
                    weight * costs.false_positive * slope * (1.0 - prediction)
                };
            }
            Cow::Owned(adjusted)
        }
    }
}

fn windowed_predictions(
    parameters: &[f32],
    t: &[f32],
    ratings: &[f32],
    weights: &[f32],
    seq_len: usize,
    batch_size: usize,
) -> Vec<f32> {
    let fsrs = FSRS::new(parameters).expect("training parameters are valid");
    let mut predictions = vec![0.5; weights.len()];
    for column in 0..batch_size {
        let mut state = crate::MemoryState {
            stability: 0.0,
            difficulty: 0.0,
            stability_fast: 0.0,
        };
        for row in 0..seq_len {
            let index = row * batch_size + column;
            if row > 0 && weights[index] != 0.0 {
                predictions[index] = fsrs.power_forgetting_curve_for_state(t[index], state);
            }
            state = fsrs.step(t[index], ratings[index] as u32, state, row);
        }
    }
    predictions
}

fn prefix_predictions(batch: &PrefixHostBatch, parameters: &[f32]) -> Vec<f32> {
    if batch.windowed {
        return windowed_predictions(
            parameters,
            &batch.t_historys,
            &batch.r_historys,
            &batch.weights,
            batch.seq_len,
            batch.batch_size,
        );
    }
    let fsrs = FSRS::new(parameters).expect("training parameters are valid");
    (0..batch.batch_size)
        .map(|column| {
            let reviews = (0..batch.column_lengths[column])
                .map(|row| crate::FSRSReview {
                    delta_t: batch.t_historys[row * batch.batch_size + column],
                    rating: batch.r_historys[row * batch.batch_size + column] as u32,
                })
                .collect::<Vec<_>>();
            let state = fsrs.forward_reviews(&reviews, None);
            fsrs.power_forgetting_curve_for_state(batch.delta_ts[column], state)
        })
        .collect()
}

fn fsrs6_batch_grad(
    batch: &PrefixHostBatch,
    parameters: &[f32],
    objective: TrainingObjective,
) -> Vec<f32> {
    let weights = objective_weights(objective, &batch.labels, &batch.weights, || {
        prefix_predictions(batch, parameters)
    });
    let mut grad = vec![0.0f64; parameters.len()];
    if batch.windowed {
        crate::analytic_v6::card_loss_and_grad(
            parameters,
            &batch.t_historys,
            &batch.r_historys,
            batch.seq_len,
            batch.batch_size,
            &batch.column_lengths,
            &batch.labels,
            &weights,
            &mut grad,
        );
    } else {
        crate::analytic_v6::batch_loss_and_grad(
            parameters,
            &batch.t_historys,
            &batch.r_historys,
            batch.seq_len,
            batch.batch_size,
            &batch.column_lengths,
            &batch.delta_ts,
            &batch.labels,
            &weights,
            &mut grad,
        );
    }
    grad.into_iter().map(|value| value as f32).collect()
}

fn render_progress(
    progress: &mut Option<ProgressCollector>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
    epoch: usize,
    epoch_total: usize,
    items_processed: usize,
    items_total: usize,
    items_skipped: usize,
) -> bool {
    let keep_going = progress.as_mut().is_none_or(|progress| {
        progress.render_train(
            epoch,
            epoch_total,
            items_processed,
            items_total,
            items_skipped,
        )
    });
    #[cfg(all(target_os = "wasi", target_env = "p1"))]
    let keep_going = keep_going
        && observer(ItemProgress {
            current: epoch.saturating_sub(1) * items_total + items_processed,
            total: epoch_total * items_total - items_skipped,
        });
    keep_going
}

/// Items of the last epoch that a budget of `steps` batches never reaches. Replays the training
/// loop's shuffles, so the progress total is exact from the first batch on.
fn items_past_step_budget(batch_sizes: &[usize], steps: usize, epochs: usize, seed: u64) -> usize {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order = (0..batch_sizes.len()).collect::<Vec<_>>();
    for _ in 0..epochs {
        order.shuffle(&mut rng);
    }
    let last_epoch_steps = steps - (epochs - 1) * batch_sizes.len();
    let skipped = &order[last_epoch_steps..];
    skipped.iter().map(|&index| batch_sizes[index]).sum()
}

#[derive(Debug, Clone)]
struct HostAdam {
    moment_1: Vec<f32>,
    moment_2: Vec<f32>,
    time: i32,
}

/// Decoupled anchor toward the starting parameters: after each Adam step
/// `w -= lr * decay_k * (w - init)`, with `decay_k = weight_decay / sigma^2` per parameter (the
/// per-parameter scale the L2 term used). It acts on the weights, not on the gradient, so it
/// does not fight Adam's per-parameter normalization.
struct DecoupledAnchor {
    init: Vec<f32>,
    decay: Vec<f32>,
}

impl DecoupledAnchor {
    fn new(init: &[f32], weight_decay: f64, params_stddev: &[f32]) -> Self {
        let decay = (0..init.len())
            .map(|i| {
                let sigma = params_stddev.get(i).copied().unwrap_or(f32::INFINITY) as f64;
                (weight_decay / (sigma * sigma)) as f32
            })
            .collect();
        Self {
            init: init.to_vec(),
            decay,
        }
    }
}

impl HostAdam {
    fn new(parameter_len: usize) -> Self {
        Self {
            moment_1: vec![0.0; parameter_len],
            moment_2: vec![0.0; parameter_len],
            time: 0,
        }
    }

    fn step(&mut self, parameters: &mut [f32], grad: &[f32], lr: f64) {
        self.update::<false>(parameters, grad, lr, None);
    }

    /// NAdam: the momentum is bias-corrected with the NEXT step's denominator as well as this
    /// one's, so the update leans on the gradient about to be seen, not only the one just used.
    /// `anchor` adds a decoupled weight decay on top of the Adam step (see `DecoupledAnchor`).
    fn step_nadam(
        &mut self,
        parameters: &mut [f32],
        grad: &[f32],
        lr: f64,
        anchor: Option<&DecoupledAnchor>,
    ) {
        self.update::<true>(parameters, grad, lr, anchor);
    }

    fn update<const NADAM: bool>(
        &mut self,
        parameters: &mut [f32],
        grad: &[f32],
        lr: f64,
        anchor: Option<&DecoupledAnchor>,
    ) {
        self.time += 1;
        let m_correction = 1.0 - ADAM_BETA_1.powi(self.time);
        let m_correction_next = 1.0 - ADAM_BETA_1.powi(self.time + 1);
        let v_correction = 1.0 - ADAM_BETA_2.powi(self.time);
        let step = lr as f32;
        for (index, ((parameter, (moment_1, moment_2)), &grad)) in parameters
            .iter_mut()
            .zip(self.moment_1.iter_mut().zip(&mut self.moment_2))
            .zip(grad)
            .enumerate()
        {
            *moment_1 = *moment_1 * ADAM_BETA_1 + grad * (1.0 - ADAM_BETA_1);
            *moment_2 = *moment_2 * ADAM_BETA_2 + grad.powi(2) * (1.0 - ADAM_BETA_2);
            let momentum = if NADAM {
                *moment_1 / m_correction_next * ADAM_BETA_1
                    + grad * (1.0 - ADAM_BETA_1) / m_correction
            } else {
                *moment_1 / m_correction
            };
            let w = *parameter;
            let decayed = anchor.map_or(0.0, |anchor| {
                let decay = anchor.decay.get(index).copied().unwrap_or(0.0);
                step * decay * (w - anchor.init.get(index).copied().unwrap_or(w))
            });
            *parameter =
                w - step * momentum / ((*moment_2 / v_correction).sqrt() + ADAM_EPSILON) - decayed;
        }
    }
}

fn zero_frozen_host_grad(grad: &mut [f32], model: &ModelConfig) {
    if model.freeze_initial_stability {
        grad.iter_mut().take(4).for_each(|value| *value = 0.0);
    }
    if model.freeze_short_term_stability && grad.len() == 21 {
        grad[17..20].fill(0.0);
    }
}

fn train(
    mut train_set: Vec<WeightedFSRSItem>,
    initial_parameters: &[f32],
    config: &InternalTrainingConfig,
    objective: TrainingObjective,
    progress: Option<ProgressCollector>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
) -> Result<Vec<f32>> {
    let version = ModelVersion::from_param_count(initial_parameters.len());
    // The log-loss objective trains FSRS-7 on two threads (the classifier objective reweights each
    // batch with its predictions first, and ARM has its own NEON kernel).
    if version == ModelVersion::Fsrs7 && objective == TrainingObjective::ProbabilityLogLoss {
        return train_fsrs7_windowed(
            train_set,
            initial_parameters,
            config,
            progress,
            #[cfg(all(target_os = "wasi", target_env = "p1"))]
            observer,
        );
    }
    if version == ModelVersion::Fsrs6 && objective == TrainingObjective::ProbabilityLogLoss {
        return train_fsrs6_simd(
            train_set,
            initial_parameters,
            config,
            progress,
            #[cfg(all(target_os = "wasi", target_env = "p1"))]
            observer,
        );
    }
    let total_size = train_set.len();
    let batches = match version {
        ModelVersion::Fsrs7 => {
            TrainingBatches::Fsrs7(build_windowed_batches(train_set, config.batch_size))
        }
        // Classifier objectives reweight each batch from its predictions,
        // which only the scalar kernel supports; round the histories for it here.
        ModelVersion::Fsrs6 => {
            for item in &mut train_set {
                for review in &mut item.item.reviews {
                    review.delta_t = fsrs6_elapsed_days(review.delta_t);
                }
            }
            TrainingBatches::Fsrs6(build_fsrs6_batches(train_set, config.batch_size))
        }
    };
    train_on_batches(
        batches,
        total_size,
        initial_parameters,
        config,
        objective,
        progress,
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        observer,
    )
}

/// Train FSRS-6 log loss from either expanded items or borrowed card prefixes.
fn train_fsrs6_simd<I: FreeableItems>(
    train_set: I,
    initial_parameters: &[f32],
    config: &InternalTrainingConfig,
    progress: Option<ProgressCollector>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
) -> Result<Vec<f32>> {
    let total_size = train_set.count();
    let plans = build_batch_plans(&train_set, config.batch_size);
    let sizes: Vec<_> = plans.iter().map(BatchPlan::predictions).collect();
    // Lay out the batches in the order the first epoch visits them.
    let mut first_epoch: Vec<_> = (0..plans.len()).collect();
    first_epoch.shuffle(&mut StdRng::seed_from_u64(config.seed));
    with_gradients(&plans, train_set, &first_epoch, |gradient| {
        run_epochs(
            &sizes,
            gradient,
            total_size,
            initial_parameters,
            config,
            progress,
            #[cfg(all(target_os = "wasi", target_env = "p1"))]
            observer,
        )
    })
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn train_fsrs7_windowed<I: FreeableItems>(
    train_set: I,
    initial_parameters: &[f32],
    config: &InternalTrainingConfig,
    progress: Option<ProgressCollector>,
) -> Result<Vec<f32>> {
    let total_size = train_set.count();
    let batches = build_windowed_batches(train_set, config.batch_size);
    train_on_batches(
        TrainingBatches::Fsrs7(batches),
        total_size,
        initial_parameters,
        config,
        TrainingObjective::ProbabilityLogLoss,
        progress,
    )
}

enum TrainingBatches {
    /// FSRS-6 scalar reference kernel, used by the classifier objective.
    Fsrs6(Vec<PrefixHostBatch>),
    Fsrs7(Vec<WindowedFSRSBatch>),
}

fn train_on_batches(
    batches: TrainingBatches,
    total_size: usize,
    initial_parameters: &[f32],
    config: &InternalTrainingConfig,
    objective: TrainingObjective,
    progress: Option<ProgressCollector>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
) -> Result<Vec<f32>> {
    let optimize = |batch_sizes: &[usize], gradient: &mut BatchGradientFn<'_>| {
        run_epochs(
            batch_sizes,
            gradient,
            total_size,
            initial_parameters,
            config,
            progress,
            #[cfg(all(target_os = "wasi", target_env = "p1"))]
            observer,
        )
    };
    match batches {
        TrainingBatches::Fsrs7(batches) => {
            let sizes: Vec<_> = batches.iter().map(|b| b.real_batch_size()).collect();
            optimize(&sizes, &mut |index, parameters| {
                batches[index].grad(parameters, objective).to_vec()
            })
        }
        TrainingBatches::Fsrs6(batches) => {
            let sizes: Vec<_> = batches.iter().map(|b| b.real_batch_size).collect();
            optimize(&sizes, &mut |index, parameters| {
                fsrs6_batch_grad(&batches[index], parameters, objective)
            })
        }
    }
}

/// Mini-batch Adam over shuffled batches. `gradient(index, parameters)`
/// returns the loss gradient of batch `index`; `batch_sizes[index]` is its
/// number of predictions.
fn run_epochs(
    batch_sizes: &[usize],
    gradient: &mut BatchGradientFn<'_>,
    total_size: usize,
    initial_parameters: &[f32],
    config: &InternalTrainingConfig,
    mut progress: Option<ProgressCollector>,
    #[cfg(all(target_os = "wasi", target_env = "p1"))] observer: &mut impl FnMut(ItemProgress) -> bool,
) -> Result<Vec<f32>> {
    let version = ModelVersion::from_param_count(initial_parameters.len());
    let batch_count = batch_sizes.len();
    let mut parameters = initial_parameters.to_vec();
    let initial = parameters.clone();
    let mut adam = HostAdam::new(parameters.len());
    // FSRS-7 stops after a fixed number of steps (see FSRS7_MAX_STEPS) and anneals over exactly
    // those, like srs-benchmark's CosineAnnealingLR(T_max = batches * epochs); FSRS-6 keeps its
    // estimate of the steps a pass count implies.
    let (iterations, epochs, budget) = match version {
        ModelVersion::Fsrs7 => {
            let iterations = FSRS7_MAX_STEPS.min(batch_count * config.num_epochs);
            (
                iterations,
                iterations.div_ceil(batch_count.max(1)).max(1),
                Some(iterations),
            )
        }
        // FSRS-6 runs every pass it always ran: its `iterations` is only the annealing horizon,
        // which is an estimate, so it must not double as a stopping rule.
        ModelVersion::Fsrs6 => (
            (total_size / config.batch_size + 1) * config.num_epochs,
            config.num_epochs,
            None,
        ),
    };
    let items_skipped = budget.map_or(0, |steps| {
        items_past_step_budget(batch_sizes, steps, epochs, config.seed)
    });
    let anchor = (version == ModelVersion::Fsrs7).then(|| {
        DecoupledAnchor::new(
            initial_parameters,
            FSRS7_WEIGHT_DECAY,
            &training_v7::PARAMS_STDDEV,
        )
    });
    let mut scheduler = CosineAnnealingLR::init(iterations as f64, config.learning_rate);
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut order = (0..batch_count).collect::<Vec<_>>();
    let mut steps = 0usize;

    'epochs: for epoch in 1..=epochs {
        order.shuffle(&mut rng);
        let mut processed = 0;
        for &index in &order {
            let real_batch_size = batch_sizes[index];
            let mut grad = gradient(index, &parameters);
            let l2_weight = l2_penalty_weight(version) * config.gamma;
            let (_, l2_grad) = l2_penalty_fn(version)(
                &parameters,
                &initial,
                real_batch_size,
                total_size,
                l2_weight,
                &training_v7::PARAMS_STDDEV,
            );
            let (_, schedule_grad) = schedule_penalty_fn(version)(
                &parameters,
                real_batch_size,
                config.enable_sched_penalties,
            );
            for (index, value) in grad.iter_mut().enumerate() {
                *value += l2_grad.get(index).copied().unwrap_or(0.0)
                    + (schedule_grad.get(index).copied().unwrap_or(0.0) / total_size as f64) as f32;
            }
            zero_frozen_host_grad(&mut grad, &config.model);
            let lr = scheduler.step();
            match anchor.as_ref() {
                Some(anchor) => adam.step_nadam(&mut parameters, &grad, lr, Some(anchor)),
                None => adam.step(&mut parameters, &grad, lr),
            }
            clip_parameters_in_place(
                &mut parameters,
                config.model.num_relearning_steps,
                !config.model.freeze_short_term_stability,
            );
            processed += real_batch_size;
            if !render_progress(
                &mut progress,
                #[cfg(all(target_os = "wasi", target_env = "p1"))]
                observer,
                epoch,
                epochs,
                processed.min(total_size),
                total_size,
                items_skipped,
            ) {
                return Err(FSRSError::Interrupted);
            }
            steps += 1;
            if budget.is_some_and(|budget| steps >= budget) {
                break 'epochs;
            }
        }
    }
    Ok(parameters)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic_v6::batch::Workspace;
    use crate::dataset::prepare_training_data;
    use crate::test_helpers::relative_l2_error;

    #[test]
    fn independent_fsrs7_prefixes_match_unique_card_ids_bit_for_bit() {
        let mut fixture = crate::test_helpers::varied_card_prefixes();
        fixture.prefixes.truncate(96);
        let (train_set, _) = crate::test_helpers::items_of_card_prefixes(&fixture);
        let unique_ids = (0..train_set.len() as i64).collect();
        let independent = ComputeParametersInput {
            train_set,
            model_version: ComputeParametersVersion::Fsrs7,
            training_config: Some(TrainingConfig {
                num_epochs: 2,
                batch_size: 13,
                ..Default::default()
            }),
            ..Default::default()
        };
        let identified = ComputeParametersInput {
            card_ids: Some(unique_ids),
            ..independent.clone()
        };
        for classifier in [false, true] {
            let fit_bits = |input| {
                let parameters = if classifier {
                    compute_parameters_for_recall_classifier(input, Default::default())
                } else {
                    compute_parameters(input)
                };
                parameters
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(fit_bits(independent.clone()), fit_bits(identified.clone()));
        }
    }

    fn fsrs6_test_items(card_ids: bool) -> Vec<WeightedFSRSItem> {
        let fixture = crate::test_helpers::varied_card_prefixes();
        let (items, ids) = crate::test_helpers::items_of_card_prefixes(&fixture);
        let items = attach_card_ids(items, card_ids.then_some(ids)).unwrap();
        recency_weighted_training_items(items, ComputeParametersVersion::Fsrs6)
    }

    fn round_elapsed_days(items: &mut [WeightedFSRSItem]) {
        for item in items {
            for review in &mut item.item.reviews {
                review.delta_t = fsrs6_elapsed_days(review.delta_t);
            }
        }
    }

    /// SIMD batches keep the scalar batches' boundaries and prediction counts,
    /// and their gradients stay within the kernel's relative L2 tolerance.
    fn assert_simd_batches_match_scalar(items: &[WeightedFSRSItem], batch_size: usize) {
        let plans = build_batch_plans(items, batch_size);
        let mut rounded = items.to_vec();
        round_elapsed_days(&mut rounded);
        let scalar = build_fsrs6_batches(rounded, batch_size);
        assert_eq!(plans.len(), scalar.len());
        let mut workspace = Workspace::default();
        for (plan, reference) in plans.iter().zip(&scalar) {
            let batch = plan.layout(items);
            assert_eq!(batch.predictions, reference.real_batch_size);
            let actual = batch.gradient(&FSRS6_DEFAULT_PARAMETERS, &mut workspace);
            let expected = fsrs6_batch_grad(
                reference,
                &FSRS6_DEFAULT_PARAMETERS,
                TrainingObjective::ProbabilityLogLoss,
            );
            let error = relative_l2_error(&actual, &expected);
            assert!(
                error < 2e-4,
                "batch_size={batch_size}, relative error={error}"
            );
        }
    }

    #[test]
    fn fsrs6_deferred_preprocessing_matches_normalized_preprocessing() {
        let fixture = crate::test_helpers::varied_card_prefixes();
        let (mut items, ids) = crate::test_helpers::items_of_card_prefixes(&fixture);
        // Exercise both sides of half-day rounding and the outlier bucket boundary.
        for (i, item) in items.iter_mut().enumerate() {
            if item.reviews.len() > 1 {
                item.reviews[1].delta_t = [0.49, 0.5, 0.51, 1.49, 1.5, 1.51][i % 6];
            }
        }
        let normalized =
            normalize_for_model_version(items.clone(), ComputeParametersVersion::Fsrs6);
        let (expected_init, expected_items) = prepare_training_data(normalized);
        let (actual_init, actual_items) = prepare_fsrs6_training_data(
            attach_card_ids(items, Some(ids.clone())).unwrap(),
            |item| first_long_term_review(&item.item.reviews),
        );
        let expected_init: Vec<_> = expected_init
            .iter()
            .map(|item| {
                let review = item.first_long_term_review();
                InitialReview {
                    rating: item.reviews[0].rating,
                    delta_t: review.delta_t,
                    recalled: review.rating > 1,
                }
            })
            .collect();
        assert_eq!(actual_init, expected_init);
        let actual_items = normalize_for_model_version(
            actual_items.into_iter().map(|it| it.item).collect(),
            ComputeParametersVersion::Fsrs6,
        );
        assert_eq!(actual_items, expected_items);
        for value in [
            -1.0,
            0.0,
            0.49999997,
            0.5,
            1.5,
            100.5,
            16_777_216.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ] {
            assert_eq!(fsrs6_elapsed_days(value), value.max(0.0).round());
        }
    }

    #[test]
    fn fsrs6_simd_batches_preserve_prediction_counts_and_gradients() {
        for card_ids in [false, true] {
            for batch_size in [7, 512] {
                assert_simd_batches_match_scalar(&fsrs6_test_items(card_ids), batch_size);
            }
        }
    }

    #[test]
    fn fsrs6_flat_plan_handles_duplicate_prefixes_and_extreme_ids() {
        let mut items = fsrs6_test_items(true);
        // Missing first prefixes force the card table to grow from its minimum
        // size. Widely spaced signed IDs check the ID ordering.
        items.retain(|it| it.item.reviews.len() > 2);
        for item in &mut items {
            let id = (item.card_id.unwrap() - 1_000) / 3;
            item.card_id = Some(match id {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => -id * 1_000_000_000_000,
            });
        }
        let mut duplicates: Vec<_> = items.iter().step_by(13).cloned().collect();
        for item in &mut duplicates {
            item.weight = 0.0;
        }
        items.extend(duplicates);
        items.reverse();
        for batch_size in [1, 31, 512] {
            assert_simd_batches_match_scalar(&items, batch_size);
        }
    }

    #[test]
    fn fsrs6_training_matches_scalar_and_can_be_interrupted() {
        for card_ids in [false, true] {
            let items = fsrs6_test_items(card_ids);
            let mut rounded = items.clone();
            round_elapsed_days(&mut rounded);
            let mut config = new_internal_training_config(true, false, None);
            config.num_epochs = 2;
            config.learning_rate = 0.04;
            let reference = train_on_batches(
                TrainingBatches::Fsrs6(build_fsrs6_batches(rounded.clone(), config.batch_size)),
                items.len(),
                &FSRS6_DEFAULT_PARAMETERS,
                &config,
                TrainingObjective::ProbabilityLogLoss,
                None,
                #[cfg(all(target_os = "wasi", target_env = "p1"))]
                &mut |_| true,
            )
            .unwrap();
            let actual = train(
                items.clone(),
                &FSRS6_DEFAULT_PARAMETERS,
                &config,
                TrainingObjective::ProbabilityLogLoss,
                None,
                #[cfg(all(target_os = "wasi", target_env = "p1"))]
                &mut |_| true,
            )
            .unwrap();
            let samples: Vec<_> = rounded.into_iter().map(|item| item.item).collect();
            let log_loss = |parameters: &[f32]| {
                FSRS::new(parameters)
                    .unwrap()
                    .evaluate(samples.clone(), |_| true)
                    .unwrap()
                    .log_loss
            };
            let (actual_loss, expected_loss) = (log_loss(&actual), log_loss(&reference));
            assert!(
                (actual_loss - expected_loss).abs() < 1e-5,
                "{actual_loss} != {expected_loss}"
            );
            let progress = CombinedProgressState::new_shared();
            reset_training_progress(&Some(progress.clone()), config.num_epochs, items.len());
            progress.lock().unwrap().want_abort = true;
            assert_eq!(
                train(
                    items,
                    &FSRS6_DEFAULT_PARAMETERS,
                    &config,
                    TrainingObjective::ProbabilityLogLoss,
                    Some(ProgressCollector::new(progress, 0)),
                    #[cfg(all(target_os = "wasi", target_env = "p1"))]
                    &mut |_| true,
                ),
                Err(FSRSError::Interrupted)
            );
        }
    }

    #[test]
    fn progress_completes_when_the_step_budget_cuts_an_epoch_short() {
        // Uneven batches, and step 400 is the first of epoch 58.
        let batch_sizes = [5, 3, 8, 2, 7, 4, 6];
        assert_eq!(FSRS7_MAX_STEPS % batch_sizes.len(), 1);
        let total_size = batch_sizes.iter().sum();
        let mut config = new_internal_training_config(true, true, None);
        config.num_epochs = 100;
        let progress = CombinedProgressState::new_shared();
        reset_training_progress(&Some(progress.clone()), config.num_epochs, total_size);
        let read = || {
            let state = progress.lock().unwrap();
            (state.current(), state.total())
        };
        let mut updates = Vec::new();
        run_epochs(
            &batch_sizes,
            &mut |_, parameters| {
                updates.push(read());
                vec![0.0; parameters.len()]
            },
            total_size,
            &DEFAULT_PARAMETERS,
            &config,
            Some(ProgressCollector::new(progress.clone(), 0)),
            #[cfg(all(target_os = "wasi", target_env = "p1"))]
            &mut |_| true,
        )
        .unwrap();
        updates.push(read());
        // The first read is the state before any batch.
        let updates = &updates[1..];
        assert_eq!(updates.len(), FSRS7_MAX_STEPS);
        let (last, total) = updates[updates.len() - 1];
        assert!(total > 0);
        assert_eq!(last, total);
        assert!(updates.iter().all(|u| u.0 <= u.1 && u.1 == total));
        assert!(updates.windows(2).all(|pair| pair[0].0 < pair[1].0));

        // The public API, with a batch per card: 9 passes exceed the step budget, 2 do not.
        let fixture = crate::test_helpers::varied_card_prefixes();
        let (train_set, card_ids) = crate::test_helpers::items_of_card_prefixes(&fixture);
        for (model_version, num_epochs, cut_short) in [
            (ComputeParametersVersion::Fsrs7, 9, true),
            (ComputeParametersVersion::Fsrs7, 2, false),
            (ComputeParametersVersion::Fsrs6, 2, false),
        ] {
            let progress = CombinedProgressState::new_shared();
            compute_parameters(ComputeParametersInput {
                train_set: train_set.clone(),
                card_ids: Some(card_ids.clone()),
                progress: Some(progress.clone()),
                model_version,
                training_config: Some(TrainingConfig {
                    num_epochs,
                    batch_size: 1,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
            let state = progress.lock().unwrap();
            let split = &state.splits[0];
            assert_eq!(split.items_processed < split.items_total, cut_short);
            assert!(state.total() > 0);
            assert_eq!(state.current(), state.total());
        }
    }

    #[test]
    fn items_without_reviews_are_rejected_instead_of_panicking() {
        let fixture = crate::test_helpers::varied_card_prefixes();
        let (mut items, _) = crate::test_helpers::items_of_card_prefixes(&fixture);
        items.push(FSRSItem { reviews: vec![] });
        for model_version in [
            ComputeParametersVersion::Fsrs6,
            ComputeParametersVersion::Fsrs7,
        ] {
            let progress = CombinedProgressState::new_shared();
            let input = ComputeParametersInput {
                train_set: items.clone(),
                progress: Some(progress.clone()),
                model_version,
                ..Default::default()
            };
            assert_eq!(
                compute_parameters(input.clone()),
                Err(FSRSError::InvalidInput)
            );
            assert!(progress.lock().unwrap().finished());
            assert_eq!(
                compute_parameters_for_recall_classifier(input, Default::default()),
                Err(FSRSError::InvalidInput)
            );
        }
    }

    #[test]
    fn fsrs6_classifier_uses_warm_start_with_and_without_training() {
        let mut first_reviews = Vec::new();
        let mut later_reviews = Vec::new();
        for card in 0..120 {
            let reviews = vec![
                FSRSReview {
                    rating: 3,
                    delta_t: 0.0,
                },
                FSRSReview {
                    rating: if card % 5 == 0 { 1 } else { 3 },
                    delta_t: 2.0,
                },
                FSRSReview {
                    rating: if card % 3 == 0 { 1 } else { 4 },
                    delta_t: (card % 11 + 1) as f32,
                },
            ];
            if card < 100 {
                first_reviews.push(FSRSItem {
                    reviews: reviews[..2].to_vec(),
                });
            }
            later_reviews.push(FSRSItem { reviews });
        }
        let mut items = first_reviews;
        items.extend(later_reviews);
        let mut warm_start = FSRS6_DEFAULT_PARAMETERS.to_vec();
        warm_start[4] += 0.5;
        let classifier = RecallClassifierTrainingConfig {
            initial_parameters: Some(warm_start.clone()),
            ..Default::default()
        };
        for count in [0, 7, 8, 63] {
            let progress = CombinedProgressState::new_shared();
            let input = ComputeParametersInput {
                train_set: items[..count].to_vec(),
                progress: Some(progress.clone()),
                model_version: ComputeParametersVersion::Fsrs6,
                ..Default::default()
            };
            assert_eq!(
                compute_parameters_for_recall_classifier(input, classifier.clone()).unwrap(),
                warm_start
            );
            assert!(progress.lock().unwrap().finished());
        }

        let input = ComputeParametersInput {
            train_set: items,
            model_version: ComputeParametersVersion::Fsrs6,
            training_config: Some(TrainingConfig {
                num_epochs: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let warm = compute_parameters_for_recall_classifier(input.clone(), classifier).unwrap();
        let default = compute_parameters_for_recall_classifier(input, Default::default()).unwrap();
        assert!(warm.iter().all(|parameter| parameter.is_finite()));
        assert_ne!(warm, default);
    }

    #[test]
    fn fsrs6_extreme_interval_training_matches_scalar_parameters() {
        let reviews = vec![
            crate::FSRSReview {
                rating: 1,
                delta_t: 0.0,
            },
            crate::FSRSReview {
                rating: 1,
                delta_t: 1.0,
            },
            crate::FSRSReview {
                rating: 3,
                delta_t: f32::MAX,
            },
        ];
        let mut train_set = vec![
            FSRSItem {
                reviews: reviews[..2].to_vec()
            };
            32
        ];
        train_set.extend(vec![FSRSItem { reviews }; 64]);
        // main's scalar trainer on this input, including initialization and one Adam step.
        let expected = [
            0.0001,
            0.00060995284,
            0.0010879717,
            0.003913019,
            6.4133,
            0.8334,
            3.0194,
            0.001,
            1.8722,
            0.1666,
            0.796,
            1.4835,
            0.0614,
            0.2629,
            1.6483,
            0.6014,
            1.8729,
            0.5425,
            0.0912,
            0.0658,
            0.19420001,
        ];
        for with_card_ids in [false, true] {
            let actual = compute_parameters(ComputeParametersInput {
                train_set: train_set.clone(),
                card_ids: with_card_ids.then(|| (0..32).chain(0..64).collect()),
                model_version: ComputeParametersVersion::Fsrs6,
                training_config: Some(TrainingConfig {
                    num_epochs: 1,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(actual.is_finite());
                assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn fsrs7_schedule_penalty_matches_srs_benchmark_at_default_parameters() {
        // srs-benchmark's fsrs7_interval_growth_penalty (models/fsrs_v7_interval_penalty.py:
        // n_reviews=10, target_dr=0.90, n_newton=7, target_drs=[0.99]) at the default
        // parameters, in float64 on the float32 defaults: 0.5 * p1 + 0.0015 * p2 and its gradient.
        let (value, grad) = training_v7::schedule_penalty_value_and_grad(&DEFAULT_PARAMETERS, 1);
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
        assert!(rel(value, 14.998_915_973_553_904) < 1e-5, "value {value}");
        for (i, expected) in [
            (8, -32.576_350_763_017_714),
            (24, -81.173_724_214_615_59),
            (27, 178.330_310_865_621_58),
            (28, -35.765_895_909_966_43),
            (29, 31.495_477_583_159_32),
            (31, 37.048_638_305_938_38),
        ] {
            assert!(rel(grad[i], expected) < 1e-4, "grad[{i}] = {}", grad[i]);
        }
    }

    #[test]
    fn fsrs7_recency_weights_match_srs_benchmark() {
        // srs-benchmark FSRS-7: 0.0667 + 0.9333 * (i / n)^11.25, 0-based i, denominator n.
        let items = (0..4)
            .map(|_| WeightedFSRSItem {
                weight: 0.0,
                item: FSRSItem { reviews: vec![] },
                card_id: None,
            })
            .collect::<Vec<_>>();
        let weights = recency_weighted_training_items(items, ComputeParametersVersion::Fsrs7)
            .iter()
            .map(|item| item.weight)
            .collect::<Vec<_>>();
        let expected = [0.0f64, 0.25, 0.5, 0.75].map(|x| (0.0667 + 0.9333 * x.powf(11.25)) as f32);
        assert_eq!(weights, expected);
        // pow_11_25 against powf: at most 1 ulp apart after the f32 cast.
        for n in [3usize, 1000, 4097, 65_536, 99_991] {
            for idx in 0..n {
                let x = idx as f64 / n as f64;
                let a = (0.0667 + 0.9333 * x.powf(11.25)) as f32;
                let b = (0.0667 + 0.9333 * pow_11_25(x)) as f32;
                assert!(
                    a.to_bits().abs_diff(b.to_bits()) <= 1,
                    "n={n} idx={idx}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn default_training_config_uses_the_model_version_defaults() {
        for (version, epochs, learning_rate, batch_size) in [
            (ComputeParametersVersion::Fsrs7, 9, 0.024, 192),
            (ComputeParametersVersion::Fsrs6, 5, 4e-2, 512),
        ] {
            let mut config = InternalTrainingConfig::new(ModelConfig::default());
            apply_training_config(&mut config, Some(TrainingConfig::default()), version);
            assert_eq!(
                (config.num_epochs, config.learning_rate, config.batch_size),
                (epochs, learning_rate, batch_size)
            );
        }
    }

    #[test]
    fn no_training_config_uses_the_model_version_defaults() {
        // Passing no TrainingConfig trains with the same schedule as TrainingConfig::default().
        for version in [
            ComputeParametersVersion::Fsrs6,
            ComputeParametersVersion::Fsrs7,
        ] {
            let mut without = InternalTrainingConfig::new(ModelConfig::default());
            apply_training_config(&mut without, None, version);
            let mut with_default = InternalTrainingConfig::new(ModelConfig::default());
            apply_training_config(&mut with_default, Some(TrainingConfig::default()), version);
            assert_eq!(
                (
                    without.num_epochs,
                    without.learning_rate,
                    without.batch_size,
                    without.max_seq_len
                ),
                (
                    with_default.num_epochs,
                    with_default.learning_rate,
                    with_default.batch_size,
                    with_default.max_seq_len
                ),
                "{version:?}"
            );
        }
    }

    #[test]
    fn explicit_training_config_values_are_kept() {
        let mut config = InternalTrainingConfig::new(ModelConfig::default());
        let custom = TrainingConfig {
            num_epochs: 8,
            batch_size: 256,
            learning_rate: 0.02,
            ..Default::default()
        };
        apply_training_config(&mut config, Some(custom), ComputeParametersVersion::Fsrs7);
        assert_eq!(
            (config.num_epochs, config.batch_size, config.learning_rate),
            (8, 256, 0.02)
        );
    }

    #[test]
    fn l2_penalty_weight_depends_on_model_version() {
        assert_eq!(l2_penalty_weight(ModelVersion::Fsrs7), 0.0);
        assert_eq!(l2_penalty_weight(ModelVersion::Fsrs6), 0.5);
    }

    #[test]
    fn fsrs7_short_term_disabled_preserves_base2_bounds() {
        let mut train_set = Vec::new();
        let mut card_ids = Vec::new();
        for card in 0..96u32 {
            let reviews = [
                crate::FSRSReview {
                    rating: card % 4 + 1,
                    delta_t: 0.0,
                },
                crate::FSRSReview {
                    rating: if card.is_multiple_of(5) { 1 } else { 3 },
                    delta_t: if card.is_multiple_of(3) { 0.0 } else { 2.0 },
                },
                crate::FSRSReview {
                    rating: if card.is_multiple_of(6) { 1 } else { 4 },
                    delta_t: (card % 14 + 1) as f32,
                },
            ];
            for len in 2..=reviews.len() {
                train_set.push(FSRSItem {
                    reviews: reviews[..len].to_vec(),
                });
                card_ids.push(i64::from(card));
            }
        }
        let input = ComputeParametersInput {
            train_set,
            card_ids: Some(card_ids),
            enable_short_term: false,
            model_version: ComputeParametersVersion::Fsrs7,
            training_config: Some(TrainingConfig {
                num_epochs: 2,
                batch_size: 32,
                ..Default::default()
            }),
            ..Default::default()
        };

        let log_loss_params = compute_parameters(input.clone()).unwrap();
        let classifier_params = compute_parameters_for_recall_classifier(
            input,
            RecallClassifierTrainingConfig::default(),
        )
        .unwrap();

        for parameters in [log_loss_params, classifier_params] {
            assert_eq!(parameters.len(), 34);
            assert!(parameters.iter().all(|value| value.is_finite()));
            assert!(
                (parameters[25].max(0.5)..=0.99).contains(&parameters[26]),
                "w[26] = {}, w[25] = {}",
                parameters[26],
                parameters[25]
            );
            assert_eq!(FSRS::new(&parameters).unwrap().parameters(), parameters);
            for (actual, expected) in parameters[..4].iter().zip(&DEFAULT_PARAMETERS[..4]) {
                assert!((actual - expected).abs() <= 1e-6);
            }
            assert_ne!(&parameters[4..], &DEFAULT_PARAMETERS[4..]);
        }
    }
}

#[cfg(all(test, target_os = "wasi", target_env = "p1"))]
mod wasi_progress_tests {
    use super::*;
    use crate::{FSRSItem, FSRSReview, evaluate_with_time_series_splits};

    #[test]
    fn synchronous_progress_preserves_results_and_can_interrupt() {
        for model_version in [
            ComputeParametersVersion::Fsrs6,
            ComputeParametersVersion::Fsrs7,
        ] {
            for with_card_ids in [false, true] {
                let mut train_set = Vec::new();
                let mut card_ids = Vec::new();
                for card in 0..96 {
                    let reviews = [
                        FSRSReview {
                            rating: card % 4 + 1,
                            delta_t: 0.0,
                        },
                        FSRSReview {
                            rating: if card % 7 == 0 { 1 } else { 3 },
                            delta_t: 2.0,
                        },
                        FSRSReview {
                            rating: if card % 6 == 0 { 1 } else { 4 },
                            delta_t: (card % 14 + 1) as f32,
                        },
                    ];
                    for len in 2..=reviews.len() {
                        train_set.push(FSRSItem {
                            reviews: reviews[..len].to_vec(),
                        });
                        card_ids.push(i64::from(card));
                    }
                }
                let state = CombinedProgressState::new_shared();
                let input = ComputeParametersInput {
                    train_set,
                    card_ids: with_card_ids.then_some(card_ids),
                    model_version,
                    progress: Some(state.clone()),
                    training_config: Some(TrainingConfig {
                        num_epochs: 2,
                        batch_size: 32,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let expected = compute_parameters(input.clone()).unwrap();
                let mut updates = Vec::new();
                let actual = compute_parameters_with_progress(input.clone(), |update| {
                    let state = state.lock().unwrap();
                    assert!(!state.finished());
                    assert_eq!(
                        (update.current, update.total),
                        (state.current(), state.total())
                    );
                    updates.push((update.current, update.total));
                    true
                })
                .unwrap();
                assert_eq!(actual, expected);
                assert!(actual.iter().all(|value| value.is_finite()));
                assert!(updates.len() > 1);
                assert!(updates.windows(2).all(|pair| pair[0].0 < pair[1].0));
                assert_eq!(updates.last().unwrap().0, updates.last().unwrap().1);
                assert!(state.lock().unwrap().finished());
                let mut splits = Vec::new();
                let metrics = evaluate_with_time_series_splits(input.clone(), |progress| {
                    splits.push((progress.current, progress.total));
                    true
                })
                .unwrap();
                assert!(metrics.log_loss.is_finite() && metrics.rmse_bins.is_finite());
                assert_eq!(splits, vec![(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
                let mut split_calls = 0;
                let result = evaluate_with_time_series_splits(input.clone(), |_| {
                    split_calls += 1;
                    false
                });
                assert!(matches!(result, Err(FSRSError::Interrupted)));
                assert_eq!(split_calls, 1);
                let mut calls = 0;
                assert_eq!(
                    compute_parameters_with_progress(input, |_| {
                        calls += 1;
                        false
                    }),
                    Err(FSRSError::Interrupted)
                );
                assert_eq!(calls, 1);
                assert!(state.lock().unwrap().finished());
            }
        }
    }

    #[test]
    fn skipped_training_emits_no_progress() {
        assert!(
            compute_parameters_with_progress(ComputeParametersInput::default(), |_| {
                panic!("No batch was trained");
            })
            .is_ok()
        );
    }
}
