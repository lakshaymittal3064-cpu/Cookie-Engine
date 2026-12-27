# Contributing to Cookie Engine

Thank you for your interest in improving Cookie.

Contributions from chess enthusiasts, programmers, researchers
and engine testers are welcome.

## Contribution areas

- Search algorithms
- Classical evaluation
- Neural network research
- Self-play generation
- Performance optimization
- Engine testing
- Bug fixes
- Documentation

## Development workflow

1. Open an issue describing the proposed improvement.
2. Fork the repository.
3. Create a separate feature branch.
4. Implement and test your changes.
5. Commit the changes with a clear description.
6. Submit a pull request for review.

## Testing requirements

Run the tactical regression tests before submitting engine changes:

```bash
python -m test_tactics
```

For neural network changes, also run the relevant encoder,
model and training utility tests.

Strength-related changes should include reproducible benchmarks.

Report the engine versions, hardware, time control, opening
selection, number of games and win/draw/loss results.

A small number of games is not sufficient to establish a
reliable Elo improvement.

## Training contributions

Read TRAINING.md before generating or submitting training data.

Do not commit large datasets or binary model checkpoints directly
to the repository.

Open a training proposal issue before uploading large artifacts.

## Licensing and privacy

Only submit material you have permission to contribute under
compatible licensing terms.

Preserve existing copyright and license notices.

Do not include credentials, private information or personal
computer paths in commits.

## Community standards

Be respectful, constructive and transparent.

Contributions are reviewed before inclusion in official releases.

## Maintainer workflow

Review and test all changes before committing.

VS Code users can use Commit & Sync to synchronize
reviewed changes with GitHub.

Experimental engine improvements should be developed
on separate branches and reviewed before merging into main.
