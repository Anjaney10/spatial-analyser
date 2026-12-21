import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
async def _():
    # TEMPORARY Phase 1 packaging probe; replaced by the real app in Phase 4.
    import marimo as mo

    import spatial_analyser
    from spatial_analyser.io import fetch_curated_dataset, fetch_manifest

    base = mo.notebook_location() / "public" / "data"
    manifest = await fetch_manifest(base)
    rows = []
    for entry in manifest["datasets"]:
        ds = await fetch_curated_dataset(entry["filename"], base)
        rows.append(
            f"| {entry['filename']} | {ds.n_obs} | {ds.n_vars} | {ds.counts_status} | "
            f"{ds.spatial_image is not None} |"
        )
    mo.md(
        f"spatial_analyser **{spatial_analyser.__version__}**\n\n"
        "| file | n_obs | n_vars | counts_status | image |\n|---|---|---|---|---|\n"
        + "\n".join(rows)
    )
    return


if __name__ == "__main__":
    app.run()
