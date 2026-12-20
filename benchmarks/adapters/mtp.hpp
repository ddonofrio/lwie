// Measure stock draft-mtp through llama.cpp's public common API.
#include <speculative.h>

struct Head {
    common_params_speculative config;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft{nullptr,llama_free};
    std::unique_ptr<common_speculative, common_speculative_deleter> spec;

    Head(llama_model *model, llama_context *target, llama_context_params cp) {
        check(llama_model_n_layer_nextn(model)==1 && llama_n_rs_seq(target)>=4,"Head and rollback slots");
        cp.n_rs_seq=0;
        cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other=target;
        draft.reset(llama_init_from_model(model,cp));
        check(draft && llama_n_ctx_seq(draft.get())==llama_n_ctx_seq(target),"Draft capacity");
        config.types={COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        config.draft.n_max=4;
        config.draft.ctx_tgt=target;
        config.draft.ctx_dft=draft.get();
        init();
    }

    void init() {
        spec.reset(common_speculative_init(config,1));
        check(spec && common_speculative_n_max(spec.get())==4,"Stock MTP depth");
    }

    void reset() {
        spec.reset();
        llama_memory_clear(llama_get_memory(config.draft.ctx_tgt),true);
        llama_memory_clear(llama_get_memory(draft.get()),true);
        init();
    }
};

static void mtp_trial(const json &job, const json &observed, const llama_vocab *vocab, llama_context *ctx,
                      Head &head, const ids &input, bool reset, ns load_ns) {
    auto sampler=std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)>(
        llama_sampler_init_greedy(),llama_sampler_free);
    common_batch batch(ctx);
    const int budget=job.at("output_tokens");
    const int n=int(input.size());
    const int chunk=int(llama_n_batch(ctx));
    ids history=input;
    history.reserve(n+budget);
    ids output;
    output.reserve(budget);
    std::string bytes;
    bytes.reserve(8*budget);
    std::vector<ns> times;
    times.reserve(budget);
    struct Record {int k,accepted,bonus,fallback; ns proposal,verification;};
    std::vector<Record> records;
    auto emit=[&](llama_token id){
        const bool ended=llama_vocab_is_eog(vocab,id);
        char piece[8192];
        int length=ended?0:llama_token_to_piece(vocab,id,piece,sizeof(piece),0,true);
        check(length>=0,"Decoded piece");
        times.push_back(now());
        output.push_back(id);
        bytes.append(piece,size_t(length));
        return ended || int(output.size())==budget;
    };
    ns start=now();
    if(reset)head.reset();
    ns pre=now();
    auto *spec=head.spec.get();
    auto process=[&](){
        decode(ctx,batch.get());
        check(common_speculative_process(spec,batch),"Draft state update");
    };
    for(int base=0;base<n;base+=chunk){
        batch.clear();
        for(int i=base;i<std::min(n,base+chunk);++i)batch.add(input[i],i,0,i==n-1);
        process();
    }
    llama_synchronize(ctx);
    llama_synchronize(head.draft.get());
    ns pre_end=now();
    int occupied=llama_memory_seq_pos_max(llama_get_memory(ctx),0)+1;
    common_speculative_begin(spec,0,history);
    bool done=emit(llama_sampler_sample(sampler.get(),ctx,-1));
    while(!done){
        ns began=now();
        auto anchor=output.back();
        int at=int(history.size());
        int k=std::min(4,budget-int(output.size()));
        ids drafts;
        auto &request=common_speculative_get_draft_params(spec,0);
        request={true,k,at,anchor,&history,&drafts};
        common_speculative_draft(spec);
        check(int(drafts.size())==k,"Stock MTP returned an unexpected depth");
        auto trim=[](llama_context *model,int pos) {
            auto mem=llama_get_memory(model);
            if(llama_memory_seq_pos_max(mem,0)>=pos)check(llama_memory_seq_rm(mem,0,pos,-1),"Sequence rollback");
        };
        trim(head.draft.get(),at);
        ns drafted=now();
        batch.clear();
        batch.add(anchor,at,0,true);
        for(int j=0;j<k;++j)batch.add(drafts[j],at+j+1,0,true);
        process();
        int accepted=0,bonus=0,fallback=0;
        for(int j=0;j<=k;++j) {
            auto id=llama_sampler_sample(sampler.get(),ctx,j);
            bool match=j<k && id==drafts[j];
            if(match)++accepted;
            else if(j==k)++bonus;
            else ++fallback;
            history.push_back(output.back());
            done=emit(id);
            if(done || !match)break;
        }
        common_speculative_accept(spec,0,uint16_t(accepted));
        trim(ctx,int(history.size()));
        trim(head.draft.get(),int(history.size()));
        records.push_back({k,accepted,bonus,fallback,drafted-began,now()-drafted});
    }
    ns end=now();
    json steps=json::array();
    for(const auto &r:records){
        steps.push_back({{"depth",r.k},{"proposed",r.k},{"accepted",r.accepted},{"rejected",r.k-r.accepted},
            {"fallback",r.fallback},{"bonus",r.bonus},{"draft_ns",r.proposal},{"verify_ns",r.verification}});
    }
    json lane={{"request_id","r0"},{"arrival_ns",start},{"prefill_start_ns",pre},{"prefill_end_ns",pre_end},
        {"first_token_ns",times.front()},{"last_token_ns",times.back()},{"delivery_end_ns",end},{"actual_input",n},
        {"actual_output",output.size()},{"context_capacity",llama_n_ctx_seq(ctx)},{"occupied_at_first",occupied},
        {"cache_hits",0},{"token_times_ns",times},{"mtp_steps",steps}};
    json result={{"visit",reset?"reset":"first"},{"batch_start_ns",start},{"batch_end_ns",end},
        {"requests",json::array({lane})},{"outputs",json::array({json{{"ids",output},{"bytes_hex",hex(bytes)}}})},
        {"clock_origin","host monotonic"},{"load_ns",reset?json(nullptr):json(load_ns)},
        {"reset_ns",reset?pre-start:0},{"mtp_enabled",true},{"observed",observed}};
    std::cout << result << std::endl;
}
