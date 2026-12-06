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
