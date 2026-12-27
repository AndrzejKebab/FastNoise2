#include "ErosionFilter.h"
#include "Utils.inl"

template<FastSIMD::FeatureSet SIMD>
class FastSIMD::DispatchClass<ErosionFilter, SIMD> final : public virtual ErosionFilter, public DispatchClass<Seeded<ScalableGenerator>, SIMD>
{
    FASTNOISE_IMPL_GEN_T;

    static constexpr float kTwoPi = 6.283185307179586f;
    static constexpr float kSlopeStepsPerFeature = 64;
    static constexpr int kSecondRound = 0x2C9277B5;

    template<typename... P>
    FS_FORCEINLINE float32v GenT( int32v seed, float32v x, float32v y, P... rest ) const
    {
        float32v slopeX, slopeY;
        float32v height = SourceSlope( seed, slopeX, slopeY, x, y, rest... );
        float32v target = FadeTarget( seed, height, x, y, rest... );

        float32v slope = FS::Sqrt( FS::FMulAdd( slopeX, slopeX, slopeY * slopeY ) );
        float32v mask = Onset( slope * float32v( 1.0f / mAssumedSlope ), target );

        float32v toAssumed = float32v( mAssumedSlope ) / FS::Max( slope, float32v( 1e-6f ) );
        slopeX *= toAssumed;
        slopeY *= toAssumed;

        seed += int32v( mSeedOffset );
        float frequency = 1.0f / ( mScale * mCellScale );
        float amplitude = mStrength * mScale;

        for( int octave = 0; octave < mOctaves; octave++ )
        {
            float32v inverseLength = float32v( 1 ) / FS::Max( FS::Sqrt( FS::FMulAdd( slopeX, slopeX, slopeY * slopeY ) ), float32v( 1e-6f ) );
            float32v sideX = slopeY * -inverseLength;
            float32v sideY = slopeX * inverseLength;

            float32v cosine, sine;
            Stripes( seed, x * float32v( frequency ), y * float32v( frequency ), sideX, sideY, cosine, sine );

            // A gully's steepest slope is its height times 2 pi over its width
            float32v turn = FS::Select( sine < float32v( 0 ), float32v( -1 ), float32v( 1 ) ) *
                float32v( kTwoPi * mGullyWeight * amplitude * frequency * mCellScale );
            slopeX = FS::FNMulAdd( turn, sideX, slopeX );
            slopeY = FS::FNMulAdd( turn, sideY, slopeY );

            target = Lerp( target, cosine * float32v( mGullyWeight ), mask );
            height = FS::FMulAdd( target, float32v( amplitude ), height );

            mask = float32v( 1 ) - FS::Pow( float32v( 1 ) - mask, float32v( mDetail ) );
            mask *= Onset( FS::Abs( sine ), cosine );

            seed -= int32v( -1 );
            frequency *= mLacunarity;
            amplitude *= mGain;
        }

        return height;
    }

    // Slope of the source along the first two axes, in output units per position unit
    template<typename... P>
    FS_FORCEINLINE float32v SourceSlope( int32v seed, float32v& slopeX, float32v& slopeY, float32v x, float32v y, P... rest ) const
    {
        const auto* source = this->GetSourceSIMD( mSource );
        float32v value;
        float32v unused[2];
        bool exact;

        if constexpr( sizeof...( P ) == 0 )
            exact = source->GenGradient( seed, x, y, value, slopeX, slopeY );
        else if constexpr( sizeof...( P ) == 1 )
            exact = source->GenGradient( seed, x, y, rest..., value, slopeX, slopeY, unused[0] );
        else
            exact = source->GenGradient( seed, x, y, rest..., value, slopeX, slopeY, unused[0], unused[1] );

        if( exact )
        {
            float32v perUnit( 1.0f / source->SlopeCellSize() );
            slopeX *= perUnit;
            slopeY *= perUnit;
            return value;
        }

        float32v step( mScale * ( 1.0f / kSlopeStepsPerFeature ) );
        float32v perStep( kSlopeStepsPerFeature / ( 2.0f * mScale ) );
        slopeX = ( source->Gen( seed, x + step, y, rest... ) - source->Gen( seed, x - step, y, rest... ) ) * perStep;
        slopeY = ( source->Gen( seed, x, y + step, rest... ) - source->Gen( seed, x, y - step, rest... ) ) * perStep;
        return source->Gen( seed, x, y, rest... );
    }

    template<typename... P>
    FS_FORCEINLINE float32v FadeTarget( int32v seed, float32v height, P... pos ) const
    {
        float32v target = this->GetSourceValue( mFadeTarget, seed, pos... );

        if( !mFadeTarget.simdGeneratorPtr )
        {
            target += ( height - float32v( mValleyHeight ) ) * float32v( 2.0f / ( mPeakHeight - mValleyHeight ) ) - float32v( 1 );
        }

        return FS::Max( FS::Min( target, float32v( 1 ) ), float32v( -1 ) );
    }

    // 0 on level ground, easing out to 1; where is -1 in a crease and 1 on a ridge
    FS_FORCEINLINE float32v Onset( float32v slope, float32v where ) const
    {
        float32v rounding = Lerp( float32v( mCreaseRounding ), float32v( mRidgeRounding ), FS::FMulAdd( where, float32v( 0.5f ), float32v( 0.5f ) ) );
        float32v rest = float32v( 1 ) - FS::Min( slope * ( float32v( 1 ) - rounding ), float32v( 1 ) );
        return FS::FNMulAdd( rest, rest, float32v( 1 ) );
    }

    // Cosine and sine of stripes that vary along the side direction, blended over the 4 x 4 cells around the point
    FS_FORCEINLINE void Stripes( int32v seed, float32v x, float32v y, float32v sideX, float32v sideY, float32v& cosine, float32v& sine ) const
    {
        float32v cellX = FS::Floor( x - float32v( 0.5f ) );
        float32v cellY = FS::Floor( y - float32v( 0.5f ) );
        int32v primedX = ( FS::Convert<int32_t>( cellX ) + int32v( -1 ) ) * int32v( Primes::X );
        int32v primedYBase = ( FS::Convert<int32_t>( cellY ) + int32v( -1 ) ) * int32v( Primes::Y );

        // From the corner of each cell to the point
        float32v offsetX = x - cellX + float32v( 1 );
        float32v offsetYBase = y - cellY + float32v( 1 );

        float32v phaseScale( kTwoPi * mCellScale );
        float32v weights( 0 );
        cosine = float32v( 0 );
        sine = float32v( 0 );

        for( int ix = 0; ix < 4; ix++ )
        {
            float32v offsetY = offsetYBase;
            int32v primedY = primedYBase;

            for( int iy = 0; iy < 4; iy++ )
            {
                int32v hash = HashPrimes( seed, primedX, primedY );
                // Along a row of cells one round is a regular sequence, which lines the gullies up with the axes
                hash *= int32v( kSecondRound );
                hash ^= FS::BitShiftRightZeroExtend( hash, 15 );
                float32v dx = FS::FNMulAdd( FS::Convert<float>( hash & int32v( 0xffff ) ), float32v( 1.0f / 0xffff ), offsetX );
                float32v dy = FS::FNMulAdd( FS::Convert<float>( FS::BitShiftRightZeroExtend( hash, 16 ) ), float32v( 1.0f / 0xffff ), offsetY );

                // exp( -2 * 1.5^2 ) = 0.0111: a cell outside the window is at least 1.5 away
                float32v distanceSq = FS::FMulAdd( dx, dx, dy * dy );
                float32v weight = FS::Max( FS::Exp( distanceSq * float32v( -2 ) ) - float32v( 0.011109f ), float32v( 0 ) );
                float32v phase = FS::FMulAdd( dx, sideX, dy * sideY ) * phaseScale;

                cosine = FS::FMulAdd( weight, FS::Cos( phase ), cosine );
                sine = FS::FMulAdd( weight, FS::Sin( phase ), sine );
                weights += weight;

                offsetY -= float32v( 1 );
                primedY += int32v( Primes::Y );
            }
            offsetX -= float32v( 1 );
            primedX += int32v( Primes::X );
        }

        float32v inverseWeights = float32v( 1 ) / weights;
        cosine *= inverseWeights;
        sine *= inverseWeights;

        float32v length = FS::Sqrt( FS::FMulAdd( cosine, cosine, sine * sine ) );
        float32v normalise = float32v( 1 ) / FS::Max( Lerp( float32v( 1 ), length, float32v( mNormalization ) ), float32v( 1e-3f ) );
        cosine *= normalise;
        sine *= normalise;
    }
};
