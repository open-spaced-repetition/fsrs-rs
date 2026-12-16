use fsrs::{FSRS, MemoryState};
use jiff::{ToSpan, ZonedDateTime};

struct Card {
    due: ZonedDateTime,
    memory_state: Option<MemoryState>,
    scheduled_days: u32,
    last_review: Option<ZonedDateTime>,
}

impl Card {
    pub fn new() -> Self {
        Self {
            due: ZonedDateTime::now(),
            last_review: None,
            memory_state: None,
            scheduled_days: 0,
        }
    }
}

fn schedule_new_card() -> Result<(), Box<dyn std::error::Error>> {
    // Create a new card
    let mut card = Card::new();

    // Set desired retention
    let desired_retention = 0.9;

    // Create a new FSRS model
    let fsrs = FSRS::default();

    // Get next states for a new card
    let next_states = fsrs.next_states(card.memory_state, desired_retention, 0)?;

    // Display the intervals for each rating
    println!(
        "Again interval: {} days",
        next_states.again.interval.round().max(1.0)
    );
    println!(
        "Hard interval: {} days",
        next_states.hard.interval.round().max(1.0)
    );
    println!(
        "Good interval: {} days",
        next_states.good.interval.round().max(1.0)
    );
    println!(
        "Easy interval: {} days",
        next_states.easy.interval.round().max(1.0)
    );

    // Assume the card was reviewed and the rating was `good`
    let next_state = next_states.good;
    let interval = next_state.interval.round().max(1.0) as i64;

    // Update the card with the new memory state and interval
    let now = ZonedDateTime::now();
    card.memory_state = Some(next_state.memory);
    card.scheduled_days = interval as u32;
    card.last_review = Some(now.clone());
    card.due = now + interval.days();

    println!("Next review due: {}", card.due);
    println!("Memory state: {:?}", card.memory_state);
    Ok(())
}

fn schedule_existing_card() -> Result<(), Box<dyn std::error::Error>> {
    let now = ZonedDateTime::now();
    // Create an existing card with memory state and last review date
    let mut card = Card {
        due: now.clone(),                          // Due today
        last_review: Some(now.clone() - 7.days()), // Last reviewed 7 days ago
        memory_state: Some(MemoryState {
            stability: 7.0,
            stability_fast: 7.0,
            difficulty: 5.0,
        }),
        scheduled_days: 7,
    };

    // Set desired retention
    let desired_retention = 0.9;

    // Create a new FSRS model
    let fsrs = FSRS::default();

    // Calculate the elapsed time since the last review
    let elapsed_days = (now
        .duration_since(card.last_review.as_ref().unwrap())
        .as_secs()
        / (24 * 60 * 60)) as u32;

    // Get next states for an existing card
    let next_states = fsrs.next_states(card.memory_state, desired_retention, elapsed_days)?;

    // Display the intervals for each rating
    println!(
        "Again interval: {} days",
        next_states.again.interval.round().max(1.0)
    );
    println!(
        "Hard interval: {} days",
        next_states.hard.interval.round().max(1.0)
    );
    println!(
        "Good interval: {} days",
        next_states.good.interval.round().max(1.0)
    );
    println!(
        "Easy interval: {} days",
        next_states.easy.interval.round().max(1.0)
    );

    // Assume the card was reviewed and the rating was `again`
    let next_state = next_states.again;
    let interval = next_state.interval.round().max(1.0) as i64;

    // Update the card with the new memory state and interval
    let now = ZonedDateTime::now();
    card.memory_state = Some(next_state.memory);
    card.scheduled_days = interval as u32;
    card.last_review = Some(now.clone());
    card.due = now + interval.days();

    println!("Next review due: {}", card.due);
    println!("Memory state: {:?}", card.memory_state);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Scheduling a new card:");
    schedule_new_card()?;

    println!("\nScheduling an existing card:");
    schedule_existing_card()?;

    Ok(())
}
