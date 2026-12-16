//! Controlled single-thread reader for IOReport response validation, not peak bandwidth.
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

fn scan(data: &[u64]) -> u64 {
    black_box(data)
        .iter()
        .fold(0u64, |sum, value| sum.wrapping_add(*value))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = 256usize * 1024 * 1024;
    let data = vec![1u64; bytes / size_of::<u64>()];
    let expected = data.len() as u64;
    if scan(&data) != expected {
        return Err("warmup checksum mismatch".into());
    }
    println!("READY,{bytes}");
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        if line? != "RUN" {
            return Err("expected RUN command".into());
        }
        let start = Instant::now();
        let mut passes = 0u64;
        let mut checksum = 0u64;
        while start.elapsed() < Duration::from_millis(500) {
            let observed = scan(&data);
            if observed != expected {
                return Err("scan checksum mismatch".into());
            }
            checksum = checksum.wrapping_add(observed);
            passes += 1;
        }
        println!(
            "DONE,{passes},{},{},{}",
            passes * bytes as u64,
            start.elapsed().as_nanos(),
            checksum
        );
        io::stdout().flush()?;
    }
    black_box(data);
    Ok(())
}
