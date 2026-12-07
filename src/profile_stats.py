




def percentage(numerator, denominator):

    return (
        100 * numerator / denominator
        if denominator else 0.0
    )


def parse_stats(stdout):

    lines = stdout.strip().splitlines()

    result = next(
        line.split()
        for line in lines
        if line.startswith("RESULT ")
    )

    sparse = dict(zip(
        (
            "restarts",
            "complete_legacy",
            "warm_start",
            "expanded",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned"
        ),
        map(int, result[4:])
    ))

    profiles = {}

    convergence = []

    remc = {
        "attempts": 0,
        "valid_moves": 0,
        "accepted_moves": 0,
        "exchanges": 0
    }

    for line in lines:

        fields = line.split()

        if not fields:
            continue

        if fields[0] == "PROFILE":

            profiles[fields[1]] = list(
                map(int, fields[2:])
            )

        elif fields[0] == "TRACE":

            convergence.append({
                "seconds": float(fields[1]),
                "contacts": int(fields[2]),
                "energy": -int(fields[2]),
                "phase": fields[3]
            })

        elif fields[0] == "REMC":

            remc = dict(zip(
                remc.keys(),
                map(int, fields[1:])
            ))

    anchor = dict(zip(
        (
            "expanded",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned",
            "closure",
            "domain",
            "complete"
        ),
        profiles["ANCHOR"]
    ))

    exact = dict(zip(
        (
            "nodes",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "complete"
        ),
        profiles["EXACT"]
    ))

    sparse["complete"] = (
        profiles["SPARSE_COMPLETE"][0]
    )

    remc["unavailable"] = (
        profiles["REMC_REJECTS"][0]
    )

    remc["invalid_moves"] = (
        profiles["REMC_REJECTS"][1]
    )

    # Check consistency of counters.

    for group in (sparse, anchor, exact):

        assert group["generated"] == (
            group["valid"] + group["overlap"]
        )

    assert remc["attempts"] == (
        remc["valid_moves"]
        + remc["unavailable"]
        + remc["invalid_moves"]
    )

    assert (
        remc["accepted_moves"]
        <= remc["valid_moves"]
    )

    contacts = -int(result[1])

    # Verify real convergence history.

    assert convergence

    assert convergence[0]["contacts"] == 0

    assert convergence[-1]["contacts"] == contacts

    for a, b in zip(
        convergence,
        convergence[1:]
    ):

        assert a["seconds"] <= b["seconds"]

        assert a["contacts"] <= b["contacts"]

    sparse["pruned"] = sum(
        sparse[k]
        for k in (
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned"
        )
    )

    anchor["pruned"] = sum(
        anchor[k]
        for k in (
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned",
            "closure",
            "domain"
        )
    )

    assert sparse["pruned"] <= sparse["valid"]
    assert anchor["pruned"] <= anchor["valid"]

    sparse["pruning_pct"] = percentage(
        sparse["pruned"],
        sparse["valid"]
    )

    anchor["pruning_pct"] = percentage(
        anchor["pruned"],
        anchor["valid"]
    )

    exact["bound_pruning_pct"] = percentage(
        exact["bounded"],
        exact["nodes"]
    )

    remc["acceptance_pct"] = percentage(
        remc["accepted_moves"],
        remc["valid_moves"]
    )

    return {
        "contacts": contacts,
        "sparse": sparse,
        "anchor": anchor,
        "exact": exact,
        "remc": remc,
        "convergence": convergence
    }


