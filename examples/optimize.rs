use fsrs::{ComputeParametersInput, FSRSItem, FSRSReview, compute_parameters};
use jiff::civil::{Date, date};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create review histories for cards
    let review_histories_of_cards = create_review_histories_for_cards();

    // Convert review histories to FSRSItems
    let fsrs_items: Vec<FSRSItem> = review_histories_of_cards
        .into_iter()
        .flat_map(convert_to_fsrs_item)
        .collect();

    println!("Size of FSRSItems: {}", fsrs_items.len());

    // Optimize the FSRS model using the created items
    let optimized_parameters = compute_parameters(ComputeParametersInput {
        train_set: fsrs_items,
        ..Default::default()
    })?;

    println!("Optimized parameters: {:?}", optimized_parameters);

    Ok(())
}

fn create_review_histories_for_cards() -> Vec<Vec<(Date, u32)>> {
    // This vector represents a collection of review histories for multiple cards.
    // Each inner vector represents the review history of a single card.
    // The structure is as follows:
    // - Outer vector: Contains review histories for multiple cards
    // - Inner vector: Represents the review history of a single card
    //   - Each element is a tuple: (Date, Rating)
    //     - Date: The date of the review
    //     - Rating: The rating given during the review (u32)
    //
    // The ratings typically follow this scale:
    // 1: Again, 2: Hard, 3: Good, 4: Easy
    //
    // This sample data includes various review patterns, such as:
    // - Cards with different numbers of reviews
    // - Various intervals between reviews
    // - Different rating patterns (e.g., consistently high, mixed, or improving over time)
    //
    // The data is then cycled and repeated to create a larger dataset of 100 cards.
    vec![
        vec![
            (date(2023, 1, 1), 3),
            (date(2023, 1, 2), 4),
            (date(2023, 1, 5), 3),
            (date(2023, 1, 15), 4),
            (date(2023, 2, 1), 3),
            (date(2023, 2, 20), 4),
        ],
        vec![
            (date(2023, 1, 1), 2),
            (date(2023, 1, 2), 3),
            (date(2023, 1, 4), 4),
            (date(2023, 1, 12), 3),
            (date(2023, 1, 28), 4),
            (date(2023, 2, 15), 3),
            (date(2023, 3, 5), 4),
        ],
        vec![
            (date(2023, 1, 1), 4),
            (date(2023, 1, 8), 4),
            (date(2023, 1, 24), 3),
            (date(2023, 2, 10), 4),
            (date(2023, 3, 1), 3),
        ],
        vec![
            (date(2023, 1, 1), 1),
            (date(2023, 1, 2), 1),
            (date(2023, 1, 3), 3),
            (date(2023, 1, 6), 4),
            (date(2023, 1, 16), 4),
            (date(2023, 2, 1), 3),
            (date(2023, 2, 20), 4),
        ],
        vec![
            (date(2023, 1, 1), 3),
            (date(2023, 1, 3), 3),
            (date(2023, 1, 8), 2),
            (date(2023, 1, 10), 4),
            (date(2023, 1, 22), 3),
            (date(2023, 2, 5), 4),
            (date(2023, 2, 25), 3),
        ],
        vec![
            (date(2023, 1, 1), 4),
            (date(2023, 1, 9), 3),
            (date(2023, 1, 19), 4),
            (date(2023, 2, 5), 3),
            (date(2023, 2, 25), 4),
        ],
        vec![
            (date(2023, 1, 1), 2),
            (date(2023, 1, 2), 3),
            (date(2023, 1, 5), 4),
            (date(2023, 1, 15), 3),
            (date(2023, 1, 30), 4),
            (date(2023, 2, 15), 3),
            (date(2023, 3, 5), 4),
        ],
        vec![
            (date(2023, 1, 1), 3),
            (date(2023, 1, 4), 4),
            (date(2023, 1, 14), 4),
            (date(2023, 2, 1), 3),
            (date(2023, 2, 20), 4),
        ],
        vec![
            (date(2023, 1, 1), 1),
            (date(2023, 1, 1), 3),
            (date(2023, 1, 2), 1),
            (date(2023, 1, 2), 3),
            (date(2023, 1, 3), 3),
            (date(2023, 1, 7), 3),
            (date(2023, 1, 15), 4),
            (date(2023, 1, 31), 3),
            (date(2023, 2, 15), 4),
            (date(2023, 3, 5), 3),
        ],
        vec![
            (date(2023, 1, 1), 4),
            (date(2023, 1, 10), 3),
            (date(2023, 1, 20), 4),
            (date(2023, 2, 5), 4),
            (date(2023, 2, 25), 3),
            (date(2023, 3, 15), 4),
        ],
        vec![
            (date(2023, 1, 1), 1),
            (date(2023, 1, 2), 2),
            (date(2023, 1, 3), 3),
            (date(2023, 1, 4), 4),
            (date(2023, 1, 10), 3),
            (date(2023, 1, 20), 4),
            (date(2023, 2, 5), 3),
            (date(2023, 2, 25), 4),
        ],
        vec![
            (date(2023, 1, 1), 3),
            (date(2023, 1, 5), 4),
            (date(2023, 1, 15), 3),
            (date(2023, 1, 30), 4),
            (date(2023, 2, 15), 3),
            (date(2023, 3, 5), 4),
        ],
        vec![
            (date(2023, 1, 1), 2),
            (date(2023, 1, 3), 3),
            (date(2023, 1, 7), 4),
            (date(2023, 1, 17), 3),
            (date(2023, 2, 1), 4),
            (date(2023, 2, 20), 3),
            (date(2023, 3, 10), 4),
        ],
        vec![
            (date(2023, 1, 1), 4),
            (date(2023, 1, 12), 3),
            (date(2023, 1, 25), 4),
            (date(2023, 2, 10), 3),
            (date(2023, 3, 1), 4),
        ],
    ]
    .iter()
    .cloned()
    .cycle()
    .take(100)
    .collect()
}

fn convert_to_fsrs_item(history: Vec<(Date, u32)>) -> Vec<FSRSItem> {
    let mut reviews = Vec::new();
    let mut last_date = history[0].0;
    let mut items = Vec::new();

    for (date, rating) in history {
        let delta_t = (date - last_date).get_days() as f32;
        reviews.push(FSRSReview { rating, delta_t });
        items.push(FSRSItem {
            reviews: reviews.clone(),
        });
        last_date = date;
    }

    items
        .into_iter()
        .filter(|item| item.long_term_review_cnt() > 0)
        .collect()
}
