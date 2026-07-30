def quadratic_bspline_decay(distance: float, max_distance: float) -> float:
    if distance < 0:
        raise ValueError(f"Distance must be non-negative, got {distance}")
    if max_distance <= 0:
        raise ValueError(f"Max distance must be positive, got {max_distance}")

    if 0.0 <= distance < (max_distance / 2):
        normalized_dist = distance / max_distance
        return 1.0 - 2.0 * (normalized_dist ** 2)

    elif distance < max_distance:
        normalized_dist = distance / max_distance
        return 2.0 * ((1.0 - normalized_dist) ** 2)

    else:
        return 0.0


def linear_decay(distance: float, max_distance: float) -> float:
    if distance < 0 or max_distance <= 0:
        raise ValueError("Distance and max_distance must be positive")

    if distance >= max_distance:
        return 0.0

    return 1.0 - (distance / max_distance)


distance_decay_function = quadratic_bspline_decay
