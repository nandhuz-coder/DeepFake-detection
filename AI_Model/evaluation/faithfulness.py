import torch


def deletion_test(model, image, heatmap, steps=10):
    """
    Measures how the target prediction changes
    when the most important regions are removed.
    """

    model.eval()

    with torch.no_grad():
        original_scores = model(image)

        original_fake_score = torch.logsumexp(
            original_scores[:, 1:], dim=1
        )

        batch_size, height, width = heatmap.shape

        flat_heatmap = heatmap.reshape(batch_size, -1)

        flat_image = image.clone().reshape(
            batch_size, image.shape[1], -1
        )

        deletion_scores = []

        pixels_to_remove = (
            height * width
        ) // steps

        for step in range(steps + 1):

            modified_image = flat_image.clone()

            num_pixels = min(
                step * pixels_to_remove,
                height * width
            )

            if num_pixels > 0:
                indices = torch.argsort(
                    flat_heatmap,
                    dim=1,
                    descending=True
                )[:, :num_pixels]

                modified_image.scatter_(
                    2,
                    indices.unsqueeze(1).expand(
                        -1, image.shape[1], -1
                    ),
                    0.0
                )

            modified_image = modified_image.reshape_as(image)

            scores = model(modified_image)

            fake_score = torch.logsumexp(
                scores[:, 1:], dim=1
            )

            deletion_scores.append(
                fake_score
            )

        deletion_scores = torch.stack(
            deletion_scores,
            dim=1
        )

    return deletion_scores


def insertion_test(model, image, heatmap, steps=10):
    """
    Measures how the target prediction changes
    when the most important regions are progressively revealed.
    """

    model.eval()

    batch_size, height, width = heatmap.shape

    flat_heatmap = heatmap.reshape(batch_size, -1)

    flat_image = image.clone().reshape(
        batch_size, image.shape[1], -1
    )

    # Start with a zero-valued baseline
    modified_image = torch.zeros_like(flat_image)

    insertion_scores = []

    pixels_per_step = (height * width) // steps

    with torch.no_grad():
        for step in range(steps + 1):

            if step > 0:
                num_pixels = min(
                    step * pixels_per_step,
                    height * width
                )

                indices = torch.argsort(
                    flat_heatmap,
                    dim=1,
                    descending=True
                )[:, :num_pixels]

                modified_image.scatter_(
                    2,
                    indices.unsqueeze(1).expand(
                        -1, image.shape[1], -1
                    ),
                    flat_image.gather(
                        2,
                        indices.unsqueeze(1).expand(
                            -1, image.shape[1], -1
                        )
                    )
                )

            current_image = modified_image.reshape_as(image)

            scores = model(current_image)

            fake_score = torch.logsumexp(
                scores[:, 1:], dim=1
            )

            insertion_scores.append(fake_score)

    return torch.stack(insertion_scores, dim=1)


def calculate_auc(scores):
    """
    Calculate normalized Area Under the Curve.
    """

    steps = scores.shape[1]

    x = torch.linspace(
        0, 1, steps,
        device=scores.device
    )

    auc = torch.trapezoid(scores, x=x, dim=1)

    return auc


