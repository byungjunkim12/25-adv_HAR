import numpy as np
import torch


def get_flat_grads(f, net):
    flat_grads = torch.cat([
        grad.view(-1)
        for grad in torch.autograd.grad(f, net.parameters(), create_graph=True)
    ])

    return flat_grads


def get_flat_params(net):
    return torch.cat([param.view(-1) for param in net.parameters()])


def set_params(net, new_flat_params):
    start_idx = 0
    for param in net.parameters():
        end_idx = start_idx + np.prod(list(param.shape))
        param.data = torch.reshape(
            new_flat_params[start_idx:end_idx], param.shape
        )

        start_idx = end_idx


def conjugate_gradient(Av_func, b, max_iter=10, residual_tol=1e-10):
    x = torch.zeros_like(b)
    r = b - Av_func(x)
    p = r
    rsold = r.norm() ** 2

    for _ in range(max_iter):
        Ap = Av_func(p)
        alpha = rsold / torch.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = r.norm() ** 2
        if torch.sqrt(rsnew) < residual_tol:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew

    return x


def rescale_and_linesearch(
    g, s, Hs, max_kl, L, kld, old_params, pi, max_iter=10,
    success_ratio=0.1
):
    # print('start of resandlin:', g.shape[0], 'nanCount g:', torch.isnan(g).sum().item(), 'oldP:', torch.isnan(old_params).sum().item())
    set_params(pi, old_params)
    L_old = L().detach()

    beta = torch.sqrt((2 * max_kl) / torch.dot(s, Hs))
    # a non-finite step (e.g. s^T H s <= 0) would put NaNs into the policy
    if not torch.isfinite(beta) or not torch.isfinite(s).all():
        print("Non-finite TRPO step, skipped!", end=' ')
        return old_params

    for _ in range(max_iter):
        new_params = old_params + beta * s
        # print('piNan:', torch.isnan(new_params).sum().item(), end=' ')
        # print('b:{0:.5f}, s:{1:.6f}, L_old:{2:.5f}'.format(beta.item(), torch.mean(s).item(), L().detach().item()), end=' ')
        # print('L_old:{0:.5f}'.format(L().detach().item()), end=' ') 
        set_params(pi, new_params)
        try:
            kld_new = kld().detach()
            L_new = L().detach()
        except ValueError:
            # trial step gives a non-finite policy output: reject it like any other
            beta *= 0.5
            continue

        actual_improv = L_new - L_old
        approx_improv = torch.dot(g, beta * s)
        ratio = actual_improv / approx_improv
        # print('r: {0:.2f}'.format(ratio.item()), end=' ')
        # print('ap:{0:.2f}, ac:{1:.2f}, r:{2:.2f}, L_new:{3:.5f}'.format(approx_improv, actual_improv, ratio.item(), L().detach().item()), end=' ')
        # print('L:{0:.5f}'.format(L().detach().item()), end=' ')

        # print('g:', g.shape, 's:', s.shape, end=' ')

        # print('b: {0:.2f}, g: {0:.6f}, s: {1:.6f}'.format(beta.item(), torch.mean(g).item(), torch.mean(s).item()), end=' ')
        # if ratio < 0.1:
        #     print('zero approx_improv! {0:.2f}'.format(approx_improv), end=' ')

        if ratio > success_ratio \
            and actual_improv > 0 \
                and kld_new < max_kl:
            # print(' ')
            return new_params

        beta *= 0.5
    # print(' ')

    print("The line search was failed!", g.shape)
    # don't leave pi at the last (rejected) trial parameters
    set_params(pi, old_params)
    return old_params
