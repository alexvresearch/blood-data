# blood-data

Unofficial data and numeric libraries for the [Blood](https://blood-lang.org) language.
Early days: Blood is pre-alpha, and so is this.

| Folder | Package | What it does |
|---|---|---|
| `blood-array` | `nd` | N-dimensional `f64` arrays: zero-copy views, broadcasting, reductions, matmul |

```sh
blood check
blood test
```

```blood
provide { blas.Ref } {
    let m = nd.arange(12).reshape([3, 4])?
    let gram = m.view().transpose().matmul(m.view())?
    let centered = m.sub(m.mean_axis(0)?)?
}
```

Blood has no operator overloading for library types, so it is `a.add(b)`, not `a + b`.
