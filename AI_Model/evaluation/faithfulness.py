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


