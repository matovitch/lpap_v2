# lpap_v3 idea: progressive compression before the abrupt one

Raw note from Camille, 2026-12-05 (after the s8 135k run). Kept as-is; to be discussed.

---

Ok, we will put the llm embedding idea on pause for now. I think I have an idea to explore as a sort of lpap_v3. Here it is. In lpap_v2, I think the learned latent space is constrained by the geometry of the loss function on the current architecture. A witness to this I believe is it seems the performance is relatively poor compared to a typical autoencoder (to be checked). I believe it's because we're emulating an op that is compressing a lot at once while you can learn more sophisticated mapping if you go more progressively. But I think I have an idea. What if we start with a classic autoencoder with the Cs being the widths of intermediary layers of the encoder. Now once trained we freeze the encoder part and we try to train decoders (we should name them differently of lpap decoders) for each intermediary layers of widths Cs. Now we consider these are our initial energies (we will have many, not a single one anymore but we will add a regularizer to ensure they stay like a bundle with l2 penalties, or it could be one at a time like a GAN). Then each of these energy goes through their respective surrogate, decoder, restorer and the common renderer. Now the goal is that since the energies are produced from classical autoencoder latents we will learn a more interesting energy latent from them. The idea is to do the progressive compression before doing the abrupt one. Now after this we could retrain stage 1 of lpap_v2 to learn the lossless energy and retrain a lpap_v2 from there.

---

## Clarifications (Camille, 2026-12-05, verbatim)

The ideas of the energies is to have the same dim than the input signal (32*32 = 1024 in our case). Now my idea for stage 1 lpap2 was to use the energy of the lossless latent (i.e. the input) hoping that the bundle would be as tight as possible). Yes the autoencoder encoder stay frozen till the end. (We don't use it for the 2nd mega stage that is retraining a lpap v2, note we might reuse the weights of the other modules coming from v3). The gan idea was to phase the bundle tightening from the l2 reconstruction but I guess a regularizer is more adapted here maybe.

---

## Addendum: latent-space loss (Camille, 2026-12-06, verbatim)

About the note. One last thing I'm thinking is that we could replace the image l2 loss by a backend composed by a second instance of the frozen encoder (from the initial ae not the energy one) and use the l2 on the C-latent. This way we dont try to preserve the image directly but the latent.

Clarification (verbatim): At the layer width C it came from. And indeed the second autoencoder cannot do better than the first one since it is a sort of autoencoder square. Note the second fine-tuning might fix this but even then, it is not the point. The point is to find a good energy latent space.

Addendum (Camille, 2026-12-06, verbatim): Note instead of the l2 loss on the latent we could have a look at the expected diagonal hessian to see if some features are more sensitive than others. I would guess quite balanced but might be wrong.

### Expected-Hessian rotation of the AE latent (assistant summary, agreed 2026-12-06)

Goal: make the expected Hessian of the reconstruction loss w.r.t. the C-latent diagonal, so the latent L2 (or a weighted version) compares decorrelated features.

1. After training the classic AE, estimate `G = E_x[J(z)^T J(z)]`, where `J` is the decoder Jacobian at `z = enc(x)` (Gauss-Newton form of the expected Hessian of the image L2 loss). Per tier C.
   - Cheap estimate: for random image-space vectors `v`, `J^T v` via one VJP; `E[(J^T v)(J^T v)^T] = E[J^T J]`. Or exact columns via JVPs on a data subset.
2. Eigendecompose `G = U Λ U^T`. Rotation only (`z' = U^T z`, fold `U^T` into the encoder's last layer and `U` into the decoder's first) makes the expected Hessian diagonal (`Λ`) but not balanced. To whiten, also rescale: `z' = Λ^{1/2} U^T z` on the encoder side and `z = U Λ^{-1/2} z'` (inverse eigenvalues) on the decoder side. Reconstruction is unchanged either way.
3. After whitening the expected Hessian is `I`, so plain L2 on `z'` equals the expected-Hessian metric on `z`: `|z'_1 - z'_2|^2 = (z_1 - z_2)^T G (z_1 - z_2)`. Near-zero eigenvalues blow up `Λ^{-1/2}`: clamp them or drop those (dead) directions. The eigenvalues also show feature sensitivity balance and any dead latent directions.
4. Use the rotated (and possibly `Λ`-weighted) latent for the latent-space L2 loss.

Note: this diagonalizes only the *expected* Hessian; per-sample Hessians can still be non-diagonal (that would need a Jacobian-orthogonality regularizer during training, e.g. OroJaR / isometric AE, not planned).
